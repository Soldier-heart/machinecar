# track_from_json.py
import os, json, glob, argparse, cv2
import numpy as np
from tracker.bytetrack import BYTETracker

def load_dets(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    dets = obj.get("detections", [])
    dets = np.array(dets, dtype=np.float32) if len(dets) > 0 else np.zeros((0,6), np.float32)
    return dets

def color_for_id(i):
    # 简单可重复颜色映射
    np.random.seed(i * 12345)
    return int(np.random.randint(50,255)), int(np.random.randint(50,255)), int(np.random.randint(50,255))

def main(args):
    os.makedirs(args.out_dir, exist_ok=True)
    vis_dir  = os.path.join(args.out_dir, "vis_frames")
    json_out = os.path.join(args.out_dir, "tracks_json")
    os.makedirs(vis_dir, exist_ok=True)
    os.makedirs(json_out, exist_ok=True)

    # 读取检测 JSON 列表（按帧序号排序）
    json_files = sorted(glob.glob(os.path.join(args.json_dir, "*.json")))
    assert len(json_files) > 0, f"No json found in {args.json_dir}"

    # 可选：打开原视频做可视化回写
    writer = None
    cap = None
    if args.video:
        cap = cv2.VideoCapture(args.video)
        assert cap.isOpened(), f"Open video failed: {args.video}"
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        if args.save_video:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(os.path.join(args.out_dir, "tracked.mp4"), fourcc, fps, (w, h))

    tracker = BYTETracker(
        track_thresh=args.track_thresh,
        high_thresh=args.high_thresh,
        match_thresh=args.match_thresh,
        max_lost=args.max_lost
    )

    for idx, jp in enumerate(json_files):
        dets = load_dets(jp)  # (N,6)
        tracks = tracker.update(dets)  # (M,7): [id,x1,y1,x2,y2,cls,score]

        # 保存轨迹 JSON（逐帧）
        base = os.path.splitext(os.path.basename(jp))[0]
        outp = os.path.join(json_out, f"{base}.json")
        with open(outp, "w", encoding="utf-8") as f:
            json.dump({
                "frame": base,
                "tracks": tracks.tolist()
            }, f, ensure_ascii=False)

        # 可视化：用原视频帧，或创建空画布
        if args.save_frames or args.save_video or args.view:
            if cap is not None:
                ok, frame = cap.read()
                if not ok:
                    # 若视频帧数少于 JSON 数，可降级为空白画布
                    frame = np.zeros((h, w, 3), dtype=np.uint8)
            else:
                # 无视频，构造背景
                frame = np.zeros((720, 1280, 3), dtype=np.uint8)

            for tid, x1, y1, x2, y2, cls, score in tracks:
                c = color_for_id(int(tid))
                x1,y1,x2,y2 = map(int, [x1,y1,x2,y2])
                cv2.rectangle(frame, (x1,y1), (x2,y2), c, 2)
                cv2.putText(frame, f"ID {int(tid)} {score:.2f}", (x1, max(0,y1-5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, 2)

            if args.save_frames:
                cv2.imwrite(os.path.join(vis_dir, f"{base}.jpg"), frame)
            if writer is not None:
                writer.write(frame)
            if args.view:
                cv2.imshow("ByteTrack (PC)", frame)
                if cv2.waitKey(1) == 27:
                    break

    if writer is not None:
        writer.release()
    if cap is not None:
        cap.release()
    cv2.destroyAllWindows()
    print(f"✅ Done. Tracks JSON: {json_out}")
    if args.save_video:
        print(f"✅ Tracked video: {os.path.join(args.out_dir, 'tracked.mp4')}")
    if args.save_frames:
        print(f"✅ Vis frames: {vis_dir}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--json_dir", type=str, required=True, help="Dir of per-frame detection JSON (CanonicalDet)")
    ap.add_argument("--video", type=str, default="", help="(Optional) original video for visualization")
    ap.add_argument("--out_dir", type=str, required=True, help="Output dir")
    ap.add_argument("--high_thresh", type=float, default=0.6)
    ap.add_argument("--track_thresh", type=float, default=0.5)
    ap.add_argument("--match_thresh", type=float, default=0.7)
    ap.add_argument("--max_lost", type=int, default=30)
    ap.add_argument("--save_frames", action="store_true")
    ap.add_argument("--save_video", action="store_true")
    ap.add_argument("--view", action="store_true")
    args = ap.parse_args()
    main(args)
