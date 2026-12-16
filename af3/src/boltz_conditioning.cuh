// Boltz-2 input embedding: shared by inference and the method-conditioning gate.
#pragma once
#include "common.cuh"

// boltz2's target_feat: the atom encoder's 384 columns PLUS six bias-free projections (restype,
// [profile | deletion mean], mol type, cyclic, method, modified), a sum rather than AF3's
// concatenation
__global__ void targetFeatSumK(float* tf, const int* aatype, const float* profile, const float* delMean,
                               const int* isDna, const int* isRna, const int* isLigand, const int* isModified,
                               const float* wRes, const float* wProf, const float* wMol, const float* wMethod,
                               const float* wMod, const float* dnRes, const float* dnProf, int methodId, int tokens, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)tokens * C) return;
  int token = (int)(t / C), c = (int)(t % C);
  float v = 0;
  int a = aatype[token];
  if (a >= 0 && a < 31) v += wRes[a * C + c];
  for (int k = 0; k < 31; ++k) v += profile[token * 31 + k] * wProf[k * C + c];
  v += delMean[token] * wProf[31 * C + c];
  // Boltz's DN, the DNA unknown: a DNA token adds DN's column less N's by its class-30 weight (null before the rows)
  if (dnRes && isDna && isDna[token]) v += (a == 30 ? dnRes[c] : 0.f) + profile[token * 31 + 30] * dnProf[c];
  // (a flag the batch does not carry is false everywhere)
  int mol = isLigand && isLigand[token] ? 3 : isRna && isRna[token] ? 2 : isDna && isDna[token] ? 1 : 0;
  v += wMol[mol * C + c];
  v += wMethod[methodId * C + c];               // Boltz: MD 0, X-ray 1 (the default for older inputs)
  v += wMod[(isModified && isModified[token] ? 1 : 0) * C + c];
  tf[t] += v;                                   // cyclic: no cyclic chains, so its term is zero
}
