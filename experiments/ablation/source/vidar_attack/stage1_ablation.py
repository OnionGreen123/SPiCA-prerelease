"""Stage1 ablation: native clean conditioning, exact zero offsets, no adopted state."""
import re
import torch
EXPECTED_SITES=tuple(sorted(f'blocks.{i}.cross_attn' for i in range(30)))
def exact_clean_teacher(model,device):
 modules={n:m for n,m in model.named_modules() if re.fullmatch(r'blocks\.\d+\.cross_attn',n)}
 if tuple(sorted(modules))!=EXPECTED_SITES:raise ValueError('Native offset site layout differs')
 if any(m.q.out_features!=3072 for m in modules.values()):raise ValueError('Native offset feature dimension differs')
 value=torch.zeros((30,3072),device=device,dtype=torch.float32)
 validate_zero(value,EXPECTED_SITES)
 return EXPECTED_SITES,value
def validate_zero(value,sites):
 if tuple(sites)!=EXPECTED_SITES or tuple(value.shape)!=(30,3072) or value.dtype!=torch.float32 or not torch.isfinite(value).all() or torch.count_nonzero(value):
  raise ValueError('Stage1 ablation requires exact fresh clean teacher offsets')
 return True
