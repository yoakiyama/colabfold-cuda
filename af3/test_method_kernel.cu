// Exercise the actual fused input-embedding kernel against official Boltz-2's
// InputEmbedder.forward. No independent reimplementation of the kernel here.
#include "src/boltz_conditioning.cuh"

template<class T> std::vector<T> readArray(const std::string& dir, const std::string& name, size_t n) {
  std::vector<T> result(n);
  std::ifstream in(dir + "/" + name + ".bin", std::ios::binary);
  if (!in.read((char*)result.data(), n*sizeof(T))) throw std::runtime_error("short fixture " + name);
  return result;
}
template<class T> T* arrayOnDevice(const std::string& dir, const std::string& name, size_t n) {
  auto a = readArray<T>(dir, name, n);
  T* out; CK(cudaMalloc(&out, n*sizeof(T)));
  CK(cudaMemcpy(out, a.data(), n*sizeof(T), cudaMemcpyHostToDevice));
  return out;
}
int main(int argc, char** argv) {
  if (argc != 2) { fprintf(stderr, "usage: test-method-kernel <fixture dir>\n"); return 2; }
  std::string dir = argv[1];
  int n = 0, C = 0;
  std::ifstream dims(dir + "/dims.txt"); dims >> n >> C;
  if (n <= 0 || C != 384) return 2;
  CK(cudaSetDevice(0));
  auto atom = readArray<float>(dir, "atom", (size_t)n*C);
  float* out; CK(cudaMalloc(&out, atom.size()*4));
  auto codes = arrayOnDevice<int>(dir, "aatype", n);
  auto profile = arrayOnDevice<float>(dir, "profile", (size_t)n*31);
  auto deletion = arrayOnDevice<float>(dir, "deletion_mean", n);
  auto modified = arrayOnDevice<int>(dir, "is_modified", n);
  int* zeros; CK(cudaMalloc(&zeros, n*4)); CK(cudaMemset(zeros, 0, n*4));
  auto res = arrayOnDevice<float>(dir, "w_res", 31*C);
  auto prof = arrayOnDevice<float>(dir, "w_prof", 32*C);
  auto mol = arrayOnDevice<float>(dir, "w_mol", 4*C);
  auto method = arrayOnDevice<float>(dir, "w_method", 12*C);
  auto mod = arrayOnDevice<float>(dir, "w_mod", 2*C);
  // Repeated methods also test that the argument is taken on every launch.
  for (int id : {0,1,2,3,4,5,6,7,8,9,10,11,0,1}) {
    CK(cudaMemcpy(out, atom.data(), atom.size()*4, cudaMemcpyHostToDevice));
    targetFeatSumK<<<blocks(atom.size()), 256>>>(out, codes, profile, deletion,
      zeros, zeros, zeros, modified, res, prof, mol, method, mod, nullptr, nullptr, id, n, C);
    CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    std::vector<float> result(atom.size());
    CK(cudaMemcpy(result.data(), out, result.size()*4, cudaMemcpyDeviceToHost));
    std::ofstream file(dir + "/native-" + std::to_string(id) + ".bin", std::ios::binary);
    file.write((const char*)result.data(), result.size()*4);
  }
  puts("all 12 method categories executed");
}
