// Wave27 A17-3: real Alembic C++ library tool (BSD-3 Alembic 1.8.8,
// built from source, Ogawa backend; HDF5 flavour off).
//   abc_tool dump <file.abc>   -> JSON-ish lines: objects, polymesh
//                                 vertex/face counts, xform samples
//   abc_tool write <file.abc>  -> write an 8-vert / 12-face cube
//                                 PolyMesh via Alembic Ogawa writer
// Build (external, not vendored):
//   g++ -O2 -std=c++17 wave27_abc_tool.cpp -o $EXT/abc_tool \
//     -I$EXT/install-abc/include -I/usr/include/Imath \
//     -L$EXT/install-abc/lib -lAlembic -lImath \
//     -Wl,-rpath,$EXT/install-abc/lib
#include <Alembic/Abc/All.h>
#include <Alembic/AbcCoreFactory/All.h>
#include <Alembic/AbcCoreOgawa/All.h>
#include <Alembic/AbcGeom/All.h>
#include <cstdio>
#include <cstring>
#include <string>

using namespace Alembic::Abc;
using namespace Alembic::AbcGeom;

static void walk(IObject obj, int depth) {
  std::string indent(depth * 2, ' ');
  std::printf("object %s%s type=%s children=%zu\n", indent.c_str(),
              obj.getName().c_str(),
              obj.getMetaData().get("schema").c_str(),
              obj.getNumChildren());
  if (IPolyMesh::matches(obj.getMetaData())) {
    IPolyMesh mesh(obj, kWrapExisting);
    auto sample = mesh.getSchema().getValue();
    auto pos = sample.getPositions();
    auto counts = sample.getFaceCounts();
    auto indices = sample.getFaceIndices();
    std::printf("polymesh %s verts=%zu faces=%zu indices=%zu samples=%zu\n",
                obj.getName().c_str(), pos ? pos->size() : 0,
                counts ? counts->size() : 0,
                indices ? indices->size() : 0,
                mesh.getSchema().getNumSamples());
    if (pos && pos->size()) {
      auto p0 = (*pos)[0];
      std::printf("polymesh_first_vert %.6f %.6f %.6f\n", p0.x, p0.y, p0.z);
    }
  }
  if (IXform::matches(obj.getMetaData())) {
    IXform xf(obj, kWrapExisting);
    auto s = xf.getSchema().getValue();
    auto t = s.getTranslation();
    std::printf("xform %s samples=%zu translation=%.6f %.6f %.6f\n",
                obj.getName().c_str(), xf.getSchema().getNumSamples(),
                t.x, t.y, t.z);
  }
  for (size_t i = 0; i < obj.getNumChildren(); ++i)
    walk(obj.getChild(i), depth + 1);
}

static int dump(const char* path) {
  Alembic::AbcCoreFactory::IFactory factory;
  factory.setPolicy(Alembic::Abc::ErrorHandler::kThrowPolicy);
  Alembic::AbcCoreFactory::IFactory::CoreType core;
  IArchive archive = factory.getArchive(path, core);
  if (!archive.valid()) {
    std::fprintf(stderr, "invalid archive %s\n", path);
    return 2;
  }
  std::printf("archive %s core=%s\n", path,
              core == Alembic::AbcCoreFactory::IFactory::kOgawa
                  ? "Ogawa" : "other");
  walk(archive.getTop(), 0);
  return 0;
}

static int write_cube(const char* path) {
  OArchive archive(Alembic::AbcCoreOgawa::WriteArchive(), path);
  OPolyMesh mesh(archive.getTop(), "cube");
  // 8 verts, 6 quads -> stored as 6 faces; counts reported by dump.
  const float v[8][3] = {{-1,-1,-1},{1,-1,-1},{1,1,-1},{-1,1,-1},
                         {-1,-1, 1},{1,-1, 1},{1,1, 1},{-1,1, 1}};
  const int32_t idx[24] = {0,3,2,1, 4,5,6,7, 0,1,5,4,
                           2,3,7,6, 1,2,6,5, 3,0,4,7};
  const int32_t cnt[6] = {4,4,4,4,4,4};
  V3fArraySample pos((const V3f*)v, 8);
  Int32ArraySample indices(idx, 24);
  Int32ArraySample counts(cnt, 6);
  OPolyMeshSchema::Sample sample(pos, indices, counts);
  mesh.getSchema().set(sample);
  std::printf("wrote %s verts=8 faces=6\n", path);
  return 0;
}

int main(int argc, char** argv) {
  if (argc != 3) {
    std::fprintf(stderr, "usage: abc_tool dump|write <file.abc>\n");
    return 2;
  }
  try {
    if (!std::strcmp(argv[1], "dump")) return dump(argv[2]);
    if (!std::strcmp(argv[1], "write")) return write_cube(argv[2]);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "alembic error: %s\n", e.what());
    return 3;
  }
  std::fprintf(stderr, "unknown mode %s\n", argv[1]);
  return 2;
}
