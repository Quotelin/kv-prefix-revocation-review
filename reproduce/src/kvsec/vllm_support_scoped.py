"""Extend the verified scope projection to blocks completed by model output."""

from vllm.v1.kv_offload.base import make_offload_key

from .vllm_scoped_store import AuthenticatedScopeScheduler, _TRANSFER_FIELD


class SupportScopedScheduler(AuthenticatedScopeScheduler):
    """Authorize newly completed decode blocks only in the request's private namespace."""

    def add_request(self, request):
        ticket = request.kv_transfer_params or {}
        plan = self._scope_authority.verify(ticket, request.all_token_ids, self._scope_block_tokens)
        super().add_request(request)
        # The connector keeps this scheduler-owned mapping by reference. It grows
        # only from the bound hasher as the engine itself appends output tokens.
        table = request.kv_transfer_params[_TRANSFER_FIELD]
        bound_hasher = request._block_hasher

        def project_private_outputs(current):
            hashes = bound_hasher(current)
            for digest in hashes:
                key = make_offload_key(digest, 0)
                table[key.hex()] = ("private", plan.private_namespace)
            return hashes

        request._block_hasher = project_private_outputs
