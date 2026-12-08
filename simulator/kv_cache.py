"""按物理块 ID 维护活跃引用、空块、可驱逐缓存；第 0 块保留。"""
from collections import OrderedDict


class KVBlockPool:
    def __init__(self, config):
        self.hybrid = config.architecture == "hybrid"
        self.size = config.hybrid_align_tokens if self.hybrid else config.block_size
        self.enabled = config.enable_prefix_caching
        self.usable_blocks = config.kv_blocks - 1
        self.free_blocks = list(range(1, config.kv_blocks))
        self.evictable_blocks = OrderedDict()
        self.ref_cnt = [0] * config.kv_blocks
        self.cached = {}  # 同一哈希允许多个物理副本，例如整块 prompt 的最后一块。
        self.hash_of = {}
        self.new_state_hashes = set()

    @property
    def available_blocks(self):
        return len(self.free_blocks) + len(self.evictable_blocks)

    def prepare(self, req, *, for_routing=False):
        if self.enabled or for_routing:
            s = req.spec
            for i in range((s.input_tokens + s.output_tokens - 1) // self.size):
                if i < len(s.block_hashes):
                    key = ("hash", s.block_hashes[i])
                elif (i + 1) * self.size <= s.prefix_tokens:
                    key = ("common", i)
                else:
                    key = ("private", s.req_id, i)
                req.keys.append(key)

    def lookup(self, req):
        hits = []
        if self.enabled:
            for i in range((req.target - 1) // self.size):
                copies = self.cached.get(req.keys[i])
                if not copies:
                    break
                hits.append(next(iter(copies)))
        if self.hybrid:
            while hits and not all((req.keys[len(hits)-1], g) in self.cached for g in range(3)):
                hits.pop()
        return hits

    def take(self):
        if self.free_blocks:
            b = self.free_blocks.pop()
        else:
            b, _ = self.evictable_blocks.popitem(last=False)
            self.uncache(b)
        self.ref_cnt[b] = 1
        return b

    def uncache(self, b):
        key = self.hash_of.pop(b)
        copies = self.cached[key]
        del copies[b]
        if not copies:
            del self.cached[key]

    def touch(self, b):
        if self.ref_cnt[b] == 0:
            del self.evictable_blocks[b]
        self.ref_cnt[b] += 1

    def cache(self, b, key):
        self.hash_of[b] = key
        self.cached.setdefault(key, {})[b] = None

    def release(self, blocks):
        for b in reversed(blocks):
            self.ref_cnt[b] -= 1
            if self.ref_cnt[b] == 0:
                if b in self.hash_of:
                    self.evictable_blocks[b] = None
                else:
                    self.free_blocks.append(b)
        blocks.clear()

    def required_state_pages(self, req, length, checkpoint):
        pages = {(length - 1) // self.size}
        if self.enabled and checkpoint and req.computed < req.spec.input_tokens <= length:
            pages.add(checkpoint - 1)
        return pages

    def allocate(self, req, end, hits=(), full=0, *, new_cached=None):
        size = self.size
        old = len(req.blocks)
        required = (max(end, full) + size - 1) // size - old - len(hits)
        state_hits = []
        checkpoint = (req.spec.input_tokens - 1) // size
        if self.hybrid:
            occupied = set(req.state_pages)
            if hits:
                key = req.keys[len(hits)-1]
                if key in self.new_state_hashes:
                    return False  # Mamba 状态依赖前一轮写入，同轮不可消费。
                state_hits = [next(iter(self.cached[key, g])) for g in range(3)]
                occupied.add(len(hits)-1)
            # 全长门禁与本轮实际领页是两次独立检查。
            chunk_pages = self.required_state_pages(req, end, checkpoint) - occupied
            reserve_pages = self.required_state_pages(req, max(end, full), checkpoint) - occupied
            chunk_required = (end + size - 1) // size - old - len(hits) + 3 * len(chunk_pages)
            required = max(required + 3 * len(reserve_pages), chunk_required)
        if required + sum(self.ref_cnt[b] == 0 for b in (*hits, *state_hits)) > self.available_blocks:
            return False
        for b in hits:
            self.touch(b)
            req.blocks.append(b)
        for b in state_hits:
            self.touch(b)
        if state_hits:
            req.state_pages[len(hits)-1] = state_hits
        req.blocks.extend(self.take() for _ in range(len(req.blocks), (end + size - 1) // size))
        if self.hybrid:
            for page in sorted(chunk_pages):
                req.state_pages[page] = [self.take() for _ in range(3)]
            if self.enabled and checkpoint and end >= checkpoint * size:
                states = req.state_pages.get(checkpoint - 1, ())
                for g, b in enumerate(states):
                    if b not in self.hash_of:
                        key = req.keys[checkpoint-1]
                        self.cache(b, (key, g))
                        if new_cached is not None:
                            new_cached.append(b)
                        self.new_state_hashes.add(key)
        if self.enabled:
            for i in range(max(req.computed // size, len(hits)), end // size):
                self.cache(req.blocks[i], req.keys[i])
                if new_cached is not None:
                    new_cached.append(req.blocks[i])
        return True

    def recycle_states(self, req):
        # 只释放 GPU 已处理位置之前的状态页，保留一步异步复制所需的源页。
        last = (req.computed - req.in_flight_tokens - 1) // self.size
        for page in list(req.state_pages):
            if page < last:
                self.release(req.state_pages.pop(page))

    def free(self, req):
        self.release(req.blocks)
        for blocks in req.state_pages.values():
            self.release(blocks)
        req.state_pages.clear()
