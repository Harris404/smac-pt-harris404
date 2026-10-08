"""H1: matched event attention with an optional zero-message neighbour.

The null neighbour has fixed logit zero and no parameters. With one real
neighbour its weight becomes sigmoid(real_logit), instead of identically one.
This permits rejection; it does not prove that rejection is learned/useful.
"""
import torch

from aim2.relation_branch import event_features as E, event_gnn as G


def aggregate(logits, messages, mask, allow_reject):
    if logits.shape != mask.shape or messages.shape[:2] != mask.shape or mask.dtype != torch.bool:
        raise ValueError('Misaligned event messages')
    active = mask.any(1)
    scores = logits.masked_fill(~mask, -torch.inf)
    if allow_reject:
        scores = torch.cat([torch.zeros_like(scores[:, :1]), scores], dim=1)
        weights = torch.softmax(scores, dim=1)[:, 1:]
    else:
        scores = torch.where(active[:, None], scores, torch.zeros_like(scores))
        weights = torch.softmax(scores, dim=1) * mask
    # Missing messages must not leak NaNs or be resurrected by weighting.
    values = torch.where(mask[..., None], messages, torch.zeros_like(messages))
    return (values * weights[..., None]).sum(1), weights


class NullNeighbourPassing(G.EventMessagePassing):
    def __init__(self, query_dim, hidden=32, allow_reject=True):
        super().__init__(query_dim, hidden)
        self.allow_reject = allow_reject

    def forward(self, query, tokens, mask):
        b, k, f = tokens.shape; n = len(E.TOKEN_FIELDS); p = len(E.PAYLOAD)
        if (k, f) != (3, 2 * n) or mask.shape != (b, k):
            raise ValueError('H1 must reuse the same three V2 event slots')
        topology, kinds = G.edges(mask)
        if not topology.shape[1]:
            return query.new_zeros((b, self.hidden)), topology, query.new_zeros(0)
        flat = tokens.reshape(-1, f)[topology[0]]; targets = topology[1] - b * k
        payload = torch.cat([flat[:, :p], flat[:, n:n+p]], dim=1)
        quality = torch.cat([flat[:, p:n], flat[:, n+p:], torch.nn.functional.one_hot(kinds, 3).to(flat.dtype)], dim=1)
        source = self.source(payload); edge = self.edge(quality); q = self.query(query)[targets]
        message = self.message(torch.cat([source, edge], dim=1))
        logits = self.score(torch.cat([source, edge, q], dim=1)).squeeze(-1)
        scores = query.new_zeros((b, k)); scores[targets, kinds] = logits
        messages = query.new_zeros((b, k, self.hidden)); messages[targets, kinds] = message
        context, weights = aggregate(scores, messages, mask, self.allow_reject)
        return context, topology, weights[targets, kinds]


class RejectEventSTGCN(G.EventSTGCN):
    def __init__(self, c_in, norm, allow_reject, channels=16, hidden=32):
        super().__init__(c_in, norm, 'event', channels, hidden)
        query_dim = self.events.query.in_features
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(torch.initial_seed() + 17)
            self.events = NullNeighbourPassing(query_dim, hidden, allow_reject)
