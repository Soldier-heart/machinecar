# tracker/bytetrack.py
import numpy as np

def iou_matrix(a, b):
    # a: [Na,4], b: [Nb,4] -> IOU[Na,Nb]
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    inter_x1 = np.maximum(a[:, 0:1], b[:, 0])
    inter_y1 = np.maximum(a[:, 1:2], b[:, 1])
    inter_x2 = np.minimum(a[:, 2:3], b[:, 2])
    inter_y2 = np.minimum(a[:, 3:4], b[:, 3])
    iw = np.clip(inter_x2 - inter_x1, 0, None)
    ih = np.clip(inter_y2 - inter_y1, 0, None)
    inter = iw * ih
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-6)

class STrack:
    _next_id = 1
    def __init__(self, tlbr, score, cls_id):
        self.tlbr = tlbr.astype(np.float32)  # [x1,y1,x2,y2]
        self.score = float(score)
        self.cls   = int(cls_id)
        self.lost  = 0
        self.id    = STrack._next_id
        STrack._next_id += 1

class BYTETracker:
    def __init__(self, track_thresh=0.5, high_thresh=0.6, match_thresh=0.7, max_lost=30):
        self.track_thresh = track_thresh
        self.high_thresh  = high_thresh
        self.match_thresh = match_thresh
        self.max_lost     = max_lost
        self.tracks = []

    def update(self, dets):
        """
        dets: np.ndarray (N,6) -> [x1,y1,x2,y2,score,cls]
        return: np.ndarray (M,7) -> [id,x1,y1,x2,y2,cls,score]
        """
        if dets is None or len(dets) == 0:
            for t in self.tracks: t.lost += 1
            self._gc()
            return self._export()

        high = dets[dets[:, 4] >= self.high_thresh]
        low  = dets[(dets[:, 4] < self.high_thresh) & (dets[:, 4] >= self.track_thresh)]

        self._match_and_update(high)
        self._match_and_update(low)

        # 启动新轨迹（策略：仅高分框启动）
        for d in high:
            self.tracks.append(STrack(d[:4], d[4], d[5]))

        self._gc()
        return self._export()

    def _match_and_update(self, dets):
        if len(dets) == 0 or len(self.tracks) == 0: 
            for t in self.tracks: t.lost += 1
            return
        T = np.stack([t.tlbr for t in self.tracks], 0)
        D = dets[:, :4]
        M = iou_matrix(T, D)
        used_t, used_d = set(), set()
        order = np.dstack(np.unravel_index(np.argsort(-M, axis=None), M.shape))[0]
        for ti, di in order:
            if ti in used_t or di in used_d: 
                continue
            if M[ti, di] < self.match_thresh:
                break
            # 线性平滑（可替换卡尔曼）
            t = self.tracks[ti]
            t.tlbr  = 0.8 * t.tlbr + 0.2 * dets[di, :4]
            t.score = float(dets[di, 4])
            t.cls   = int(dets[di, 5])
            t.lost  = 0
            used_t.add(ti); used_d.add(di)
        # 未匹配轨迹标记丢失
        for i, t in enumerate(self.tracks):
            if i not in used_t:
                t.lost += 1

    def _gc(self):
        self.tracks = [t for t in self.tracks if t.lost <= self.max_lost]

    def _export(self):
        if len(self.tracks) == 0:
            return np.zeros((0, 7), dtype=np.float32)
        out = []
        for t in self.tracks:
            out.append([t.id, *t.tlbr.tolist(), t.cls, t.score])
        return np.array(out, dtype=np.float32)
