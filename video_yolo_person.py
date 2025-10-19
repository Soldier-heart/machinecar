# video_yolo_person.py
import os, json, argparse, cv2, time
import numpy as np
from ultralytics import YOLO

def ensure_dir(p): os.makedirs(p, exist_ok=True)

def main(args):
    cap = cv2.VideoCapture(args.video)
    assert cap.isOpened(), f"Open video failed: {args.video}"

    # 输出结构
    base = os.path.splitext(os.path.basename(args.video))[0]
    out_root = args.out_dir
    vis_dir  = os.path.join(out_root, base, "vis_frames")
    json_dir = os.path.join(out_root, base, "json")
    ensure_dir(vis_dir); ensure_dir(json_dir)

    # 可选视频回写
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    writer = None
    if args.save_video:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        vpath = os.path.join(out_root, base, f"{base}_person.mp4")
        writer = cv2.VideoWriter(vpath, fourcc, fps, (w, h))

    model = YOLO(args.model)  # yolov8n.pt
    warmup = max(0, args.warmup)
    frame_idx, dt_sum, n_frames = 0, 0.0, 0

    while True:
        ok, frame = cap.read()
        if not ok: break
        if frame_idx % args.frame_stride != 0:
            frame_idx += 1
            continue

        t0 = time.time()
        # 只检测 person（COCO: class_id=0）
        res = model.predict(frame, classes=[0], conf=args.conf, device=args.device, verbose=False, imgsz=args.imgsz)
        r = res[0]

        # 解析为 CanonicalDet
        dets = np.zeros((0,6), dtype=np.float32)
        if r.boxes is not None and len(r.boxes) > 0:
            b = r.boxes
            xyxy = b.xyxy.cpu().numpy()
            conf = b.conf.cpu().numpy()
            cls  = b.cls.cpu().numpy()
            dets = np.concatenate([xyxy, conf[:,None], cls[:,None]], axis=1).astype(np.float32)

        # 输出 JSON（每帧）
        ts_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
        rec = {
            "video": os.path.basename(args.video),
            "frame_idx": int(frame_idx),
            "timestamp_ms": float(ts_ms),
            "detections": dets.tolist()
        }
        with open(os.path.join(json_dir, f"{frame_idx:06d}.json"), "w", encoding="utf-8") as f:
            json.dump(rec, f, ensure_ascii=False)

        # 可视化
        vis = frame.copy()
        for x1,y1,x2,y2,score,cls_id in dets:
            x1,y1,x2,y2 = map(int, [x1,y1,x2,y2])
            cv2.rectangle(vis, (x1,y1), (x2,y2), (0,255,0), 2)
            cv2.putText(vis, f"person {score:.2f}", (x1, max(0,y1-5)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

        if args.save_frames:
            cv2.imwrite(os.path.join(vis_dir, f"{frame_idx:06d}.jpg"), vis)
        if writer is not None:
            writer.write(vis)

        # 统计
        dt = time.time() - t0
        if frame_idx >= warmup:
            dt_sum += dt; n_frames += 1

        frame_idx += 1

        if args.view:
            cv2.imshow("YOLO-person", vis)
            if cv2.waitKey(1) == 27: break

    cap.release()
    if writer: writer.release()
    cv2.destroyAllWindows()

    if n_frames > 0:
        print(f"[KPI] imgsz={args.imgsz} conf={args.conf} stride={args.frame_stride} -> "
              f"Avg latency/frame={dt_sum/n_frames*1000:.1f} ms, FPS~{1.0/(dt_sum/n_frames):.1f}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--video", type=str, required=True)
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--device", type=str, default="0")     # 'cpu' or '0'
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--frame_stride", type=int, default=1) # >1 可抽帧
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--save_frames", action="store_true")
    ap.add_argument("--save_video", action="store_true")
    ap.add_argument("--view", action="store_true")
    args = ap.parse_args()
    main(args)
