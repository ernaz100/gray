// Replica with its full HDR textures, from given camera poses (built against the Replica SDK).
// render_poses mesh.ply textures glass.sur|- poses.bin out.raw size hfov_degrees exposure [depth]
// poses.bin: float64, 16 per pose: world-from-camera, row-major, camera axes right, down, forward. out.raw: u8 size x size x 3 per pose, top row first.
// With "depth" as a ninth argument each picture is followed by float32 size x size: metres along the camera's forward axis, rows as the
// picture's, 0 where nothing was drawn (mirrors: the mirror's surface).
#include <EGL.h>
#include <PTexLib.h>
#include <cmath>
#include <fstream>
#include <vector>
#include "GLCheck.h"
#include "MirrorRenderer.h"

int main(int argc, char* argv[]) {
  ASSERT(argc == 9 || argc == 10, "usage: render_poses mesh.ply textures glass.sur|- poses.bin out.raw size hfov exposure [depth]");
  const bool withDepth = argc == 10 && std::string(argv[9]) == "depth";
  const double zNear = 0.05, zFar = 100.0;
  const std::string meshFile(argv[1]), atlasFolder(argv[2]), surfaceFile(argv[3]);
  const int width = std::atoi(argv[6]), height = width;
  const double focal = width / 2.0 / std::tan(std::atof(argv[7]) * M_PI / 360.0);
  const bool serve = std::string(argv[4]) == "-";  // poses come on stdin one at a time; each is answered on out.raw (a named pipe)
  std::vector<double> values; size_t count = 0;
  if (!serve) {
    std::ifstream in(argv[4], std::ios::binary); in.seekg(0, std::ios::end); count = in.tellg() / (16 * sizeof(double)); in.seekg(0);
    values.resize(count * 16); in.read(reinterpret_cast<char*>(values.data()), count * 16 * sizeof(double));
  }

  EGLCtx egl;
  if (!checkGLVersion()) return 1;
  const GLenum frontFace = GL_CCW; glFrontFace(frontFace);
  pangolin::GlTexture render(width, height);
  pangolin::GlRenderBuffer renderBuffer(width, height);
  pangolin::GlFramebuffer frameBuffer(render, renderBuffer);
  pangolin::OpenGlRenderState s_cam(
      pangolin::ProjectionMatrixRDF_BottomLeft(width, height, focal, focal, (width - 1.0f) / 2.0f, (height - 1.0f) / 2.0f, zNear, zFar),
      pangolin::ModelViewLookAtRDF(0, 0, 4, 0, 0, 0, 0, 1, 0));
  std::vector<MirrorSurface> mirrors;
  if (surfaceFile != "-") {
    std::ifstream file(surfaceFile); picojson::value json; picojson::parse(json, file);
    for (size_t i = 0; i < json.size(); i++) mirrors.emplace_back(json[i]);
  }
  const std::string shadir = STR(SHADER_DIR);
  MirrorRenderer mirrorRenderer(mirrors, width, height, shadir);
  PTexMesh ptexMesh(meshFile, atlasFolder);
  ptexMesh.SetExposure(std::atof(argv[8]));
  pangolin::ManagedImage<Eigen::Matrix<uint8_t, 3, 1>> image(width, height);
  std::vector<float> depth(withDepth ? size_t(width) * height : 0);
  std::ofstream out(argv[5], std::ios::binary);
  std::cout << std::endl << "READY" << std::endl;
  for (size_t n = 0; serve || n < count; n++) {
    double one[16];
    if (serve) { if (!std::cin.read(reinterpret_cast<char*>(one), sizeof(one))) break; count = n + 1; }
    const double* pose = serve ? one : &values[n * 16];
    Eigen::Matrix4d T_world_camera;
    for (int r = 0; r < 4; r++) for (int c = 0; c < 4; c++) T_world_camera(r, c) = pose[r * 4 + c];
    s_cam.GetModelViewMatrix() = Eigen::Matrix4d(T_world_camera.inverse());
    frameBuffer.Bind();
    glPushAttrib(GL_VIEWPORT_BIT); glViewport(0, 0, width, height);
    glClearColor(0, 0, 0, 1); glClear(GL_DEPTH_BUFFER_BIT | GL_COLOR_BUFFER_BIT);
    glEnable(GL_CULL_FACE); ptexMesh.Render(s_cam); glDisable(GL_CULL_FACE);
    if (withDepth) {  // the depth buffer of the mesh pass, before the mirrors draw over it
      glPixelStorei(GL_PACK_ALIGNMENT, 1);
      glReadPixels(0, 0, width, height, GL_DEPTH_COMPONENT, GL_FLOAT, depth.data());
      for (float& d : depth) d = d >= 1.0f ? 0.0f : float(zNear * zFar / (zFar - double(d) * (zFar - zNear)));
    }
    glPopAttrib(); frameBuffer.Unbind();
    for (size_t i = 0; i < mirrors.size(); i++) {
      MirrorSurface& mirror = mirrors[i];
      mirrorRenderer.CaptureReflection(mirror, ptexMesh, s_cam, frontFace);
      frameBuffer.Bind(); glPushAttrib(GL_VIEWPORT_BIT); glViewport(0, 0, width, height);
      mirrorRenderer.Render(mirror, mirrorRenderer.GetMaskTexture(i), s_cam);
      glPopAttrib(); frameBuffer.Unbind();
    }
    render.Download(image.ptr, GL_RGB, GL_UNSIGNED_BYTE);
    out.write(reinterpret_cast<const char*>(image.ptr), size_t(width) * height * 3);
    if (withDepth) out.write(reinterpret_cast<const char*>(depth.data()), depth.size() * sizeof(float));
    out.flush();
  }
  std::cout << count << " views" << std::endl;
  return 0;
}
