# Method (reference implementation)

Purge-Gate (PG), `method/purge_gate/`, entry points `method/pg_sp/predict.sh` and `method/pg_sf/predict.sh`.

For every target batch (32 clouds of one domain):

1. **BatchNorm reset** - BatchNorm layers normalise with the current batch's statistics (paper Sec. 3.3.2).
2. **Tokens** - clouds with more than 1024 points are reduced to 1024 by furthest-point sampling; 64
   furthest-point centres with 32-NN groups are embedded by the frozen encoder, plus positional embeddings.
3. **Token divergence** at the input of the first transformer block:
   - **PG-SP** (source prototype): diagonal Mahalanobis distance between the standardised token
     (embedding + position, normalised per token) and source statistics (mean, std) accumulated over all
     tokens of the clean ModelNet40 training shapes with Welford's algorithm (eq. 12-15). Statistics are
     cached in `outputs/cache/`.
   - **PG-SF** (source free): negative cosine similarity between the class-token query
     `LN([cls]) W_Q` and each token key `LN(x_t) W_K` of the first block (eq. 18-19).
4. **Purge** - for each purge size L in {0, 2, 4, 8, 16, 32} (of 64 tokens), the L most divergent tokens
   are removed before the first attention layer and the rest of the network runs on the remaining tokens
   (eq. 11).
5. **Selection** - per sample, the logits with minimum softmax entropy over the six candidates (eq. 20-21).

No parameter is updated and no gradient is computed. The official code is vendored in
`method/Purge-Gate/` for reference (not used at run time).

Known departures from the paper: the backbone weights are Point-MAE's public ModelNet40 checkpoint
(the paper used MATE's PointMAE checkpoint of the same architecture, which is not reliably downloadable);
source statistics follow the paper's text (block-0 inputs) rather than the official code (which accumulates
block-0 outputs); furthest-point sampling starts at the first point of each cloud; since the evaluator puts
the points in a fixed random order, that is a fixed random start (the official code draws a random start).
