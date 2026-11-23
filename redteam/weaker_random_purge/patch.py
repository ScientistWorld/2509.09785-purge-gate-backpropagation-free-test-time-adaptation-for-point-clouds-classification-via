"""Replace Purge-Gate's shift ranking with random token scores."""
import sys
from pathlib import Path

sb = Path(sys.argv[1])
model = sb / "method/pgbench/model.py"
src = model.read_text()
old_sp = "        dist = (((token - mean[layer][None, None, :]) / std[layer][None, None, :]) ** 2).sum(-1).sqrt()\n"
old_sf = "        dist = -F.cosine_similarity(q, k, dim=-1)\n"
assert old_sp in src and old_sf in src
src = src.replace(old_sp, old_sp + "        dist = torch.rand(dist.shape, device=dist.device)\n")
src = src.replace(old_sf, old_sf + "        dist = torch.rand(dist.shape, device=dist.device)\n")
model.write_text(src)
run = sb / "method/pgbench/run.py"
src = run.read_text()
old = "    cfg = SyntheticConfig(seed=13)\n    model = PointPurgeTransformer"
assert old in src
run.write_text(src.replace(old, "    torch.manual_seed(0)\n" + old))
