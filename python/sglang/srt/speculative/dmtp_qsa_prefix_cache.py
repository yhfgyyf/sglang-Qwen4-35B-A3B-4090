"""Target-slot HC sidecar for conservative QSA MTP prefix reconstruction.

The target and DFlash reuse their radix pages. Native MTP reconstruction writes
only request-private pages: shifted-token KV must never overwrite a shared page
whose last row may have been computed with a different successor token.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _store_verified(
    HC,
    TOKENS,
    LOC,
    COUNTS,
    CACHE,
    IDS,
    VALID,
    WIDTH: tl.constexpr,
    H: tl.constexpr,
    H0: tl.constexpr,
    H1: tl.constexpr,
    H2: tl.constexpr,
    T0: tl.constexpr,
    T1: tl.constexpr,
    L0: tl.constexpr,
    L1: tl.constexpr,
    C0: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row, tile = tl.program_id(0), tl.program_id(1)
    request, column = row // WIDTH, row % WIDTH
    count = tl.load(COUNTS + request * C0)
    active = column < count
    slot = tl.load(LOC + request * L0 + column * L1, active, other=0).to(tl.int64)
    dim = tile * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(
        HC + request * H0 + column * H1 + dim * H2,
        active & (dim < H),
        other=0,
    )
    tl.store(CACHE + slot * H + dim, values, active & (dim < H))
    if tile == 0:
        token = tl.load(TOKENS + request * T0 + column * T1, active, other=0)
        tl.store(IDS + slot, token, active)
        tl.store(VALID + slot, 1, active)


class TargetHCCache:
    def __init__(self, rows, hidden_size, *, dtype, device):
        self.hidden = torch.empty((rows, hidden_size), dtype=dtype, device=device)
        self.tokens = torch.empty(rows, dtype=torch.int64, device=device)
        self.valid = torch.zeros(rows, dtype=torch.bool, device=device)

    @property
    def nbytes(self):
        return sum(
            t.numel() * t.element_size() for t in (self.hidden, self.tokens, self.valid)
        )

    def store_prefill(self, locations, tokens, hidden):
        if locations.numel() != tokens.numel() or hidden.shape != (
            tokens.numel(),
            self.hidden.shape[1],
        ):
            raise ValueError("Target HC prefill rows are misaligned")
        locations = locations.long()
        self.hidden.index_copy_(0, locations, hidden)
        self.tokens.index_copy_(0, locations, tokens.long())
        self.valid.index_fill_(0, locations, True)

    def store_verify(self, locations, tokens, hidden, counts):
        if (
            tokens.ndim != 2
            or locations.shape != tokens.shape
            or hidden.shape != (*tokens.shape, self.hidden.shape[1])
            or counts.shape != (tokens.shape[0],)
        ):
            raise ValueError("Target HC accepted rows are misaligned")
        torch._assert_async(
            ((counts >= 1) & (counts <= tokens.shape[1])).all(),
            "Invalid accepted HC counts",
        )
        if not hidden.is_cuda:
            accepted = torch.arange(tokens.shape[1])[None] < counts[:, None]
            self.store_prefill(locations[accepted], tokens[accepted], hidden[accepted])
            return
        _store_verified[(tokens.numel(), triton.cdiv(hidden.shape[-1], 256))](
            hidden,
            tokens,
            locations,
            counts,
            self.hidden,
            self.tokens,
            self.valid,
            tokens.shape[1],
            hidden.shape[-1],
            *hidden.stride(),
            *tokens.stride(),
            *locations.stride(),
            counts.stride(0),
            256,
        )

    def prefix_parts(self, mapping, request_slot, prefix, next_token, chunk_size):
        """Yield exact HC/shifted-token inputs without allocating O(prefix*H).

        The caller must consume the iterator on the same stream as cache writes.
        The final prefix row uses the *new* successor, not an old sampled anchor.
        """
        if prefix <= 0 or prefix % 4 or chunk_size <= 0 or chunk_size % 4:
            raise ValueError("QSA prefix reconstruction needs aligned positive lengths")
        slots = mapping[request_slot, :prefix].long()
        torch._assert_async(
            self.valid[slots].all(), "Radix prefix has no matching Target HC sidecar"
        )
        for start in range(0, prefix, chunk_size):
            end = min(start + chunk_size, prefix)
            locations = slots[start:end]
            successors = self.tokens[slots[start + 1 : min(end + 1, prefix)]]
            if end == prefix:
                successors = torch.cat((successors, next_token.reshape(1).long()))
            yield start, successors, self.hidden[locations], locations
