import os
import numpy as np
import pandas as pd
# ---------------------------------------------
# savgol_filter는 scipy에 있는 Savitzky-Golay 필터 함수예요.
# scipy는 environment.yml에 이미 들어 있어서 따로 설치할 필요 없어요.
# 프레임 사이 떨림 문제
from scipy.signal import savgol_filter
# ---------------------------------------------
from glob import glob
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from utils.viser_test import PoseViser

RAW_KEYPOINTS_DIR = os.path.join(ROOT, "data", "raw_keypoints")
OUT_DIR = os.path.join(ROOT, "data", "processed")

os.makedirs(OUT_DIR, exist_ok=True)


def load_raw_keypoints(npz_path):
    """Load BlazePose raw data (T,33,3)."""
    data = np.load(npz_path, allow_pickle=True)["data"]
    df = pd.DataFrame(data, columns=["frame","landmark","x","y","z","visibility"])

    pts_seq = []

    for f, group in df.groupby("frame"):
        group = group.sort_values("landmark")
        pts = group[["x","y","z"]].values  # (33,3)
        pts_seq.append(pts)

    return np.array(pts_seq)   # (T,33,3)


def create_height_corrected_target(raw_seq):
    """
    raw_seq: (T,33,3)
    Return target height corrected (T,33,3)
    """

    seq = raw_seq.copy()

    # BlazePose foot joints
    LEFT_FOOT = 31
    RIGHT_FOOT = 32

    # 모든 프레임에서 발의 y값 중 최소값 → ground level
    foot_y = np.minimum(seq[:, LEFT_FOOT, 1], seq[:, RIGHT_FOOT, 1])
    
    # reshape to (T,1) → broadcast to (T,33)
    frame_ground = foot_y[:, None]

    # 전체 시퀀스를 ground=0으로 맞춤
    seq[:, :, 1] -= frame_ground

    # 땅 아래(-)로 떨어지지 않게 clamp
    seq[:, :, 1] = np.maximum(seq[:, :, 1], 0)

    return seq

# ---------------------------------------------
# Savitzky-Golay 필터가 하는 일
# 프레임마다 앞뒤 프레임을 같이 묶어서 봐요. window=9면 앞 4개, 자기 자신, 뒤 4개예요.
# 그 9개 점에 3차 곡선을 맞추고, 곡선 위의 값으로 현재 프레임 값을 바꿔요.
# 그러면 1~2프레임짜리 잔떨림은 곡선에 맞춰 사라져요. 여러 프레임에 걸친 실제 움직임은 곡선이 따라가서 남아요.
def smooth_sequence(raw_seq, window=9, polyorder=3):
    """
    [Bonus] Savitzky-Golay 필터로 프레임 사이 떨림(jitter) 줄이기
    raw_seq: (T,33,3) → 시간축(axis=0) 방향으로 관절마다 스무딩
    window: 묶어서 볼 프레임 수 (홀수, 30fps 기준 약 0.3초)
    polyorder: 구간마다 맞추는 다항식 차수 (3 → 점프 같은 빠른 움직임은 최대한 유지)
    """
    T = raw_seq.shape[0]
    if T < window:  # 영상이 너무 짧으면 window를 줄임
        window = T if T % 2 == 1 else T - 1
    if window <= polyorder:
        return raw_seq.copy()
    return savgol_filter(raw_seq, window_length=window, polyorder=polyorder, axis=0)
# ---------------------------------------------
def export_unity_csv(motion, output_path):
    """
    motion: (T, 33, 3)
    Export Unity-compatible CSV.
    """

    T, n_landmarks, _ = motion.shape

    rows = []

    for t in range(T):
        for landmark in range(n_landmarks):

            x, y, z = motion[t, landmark]

            rows.append([
                t,
                landmark,
                float(x),
                float(y),
                float(z),
                1.0
            ])

    df = pd.DataFrame(
        rows,
        columns=[
            "frame",
            "landmark",
            "x",
            "y",
            "z",
            "visibility"
        ]
    )

    # 문자열 경로 처리
    output_path = os.path.abspath(output_path)

    os.makedirs(
        os.path.dirname(output_path),
        exist_ok=True
    )

    df.to_csv(
        output_path,
        index=False,
        encoding="utf-8"
    )

    print(f"Unity CSV saved: {output_path}")
    print(f"Frames: {T}")
    print(f"Landmarks: {n_landmarks}")
    print(f"Total rows: {len(df)}")

def main():
    paths = glob(f"{RAW_KEYPOINTS_DIR}/**/*.npz", recursive=True)
    print(f"Found {len(paths)} raw keypoint files")

    for path in paths:
        base = os.path.basename(path).replace(".npz", "")

        # -------------------------------
        # 1) Load raw BlazePose sequence
        # -------------------------------
        raw_seq = load_raw_keypoints(path)      # (T,33,3)
        raw_out_path = os.path.join(OUT_DIR, f"{base}_raw.npy")
        np.save(raw_out_path, raw_seq)
        print(f"Saved raw → {raw_out_path}")
        
        # ---------------------------------
        # [Bonus] 후처리 전 데이터도 Unity용 CSV로 저장 (전후 비교 영상용)
        export_unity_csv(raw_seq, os.path.join(OUT_DIR, f"{base}_raw.csv"))
        # ---------------------------------

        # ---------------------------------------
        # 2) Create height-corrected target (GT)
        # ---------------------------------------
        target_seq = create_height_corrected_target(raw_seq)
        target_out_path = os.path.join(OUT_DIR, f"{base}_target.npy")
        np.save(target_out_path, target_seq)
        print(f"Saved target → {target_out_path}")

        OUTPUT_PATH = (
                os.path.join(OUT_DIR,
                f"{base}_target.csv")
            )
        export_unity_csv(target_seq,OUTPUT_PATH)
       # -----------------------------------------------
       # 
        smooth_seq = smooth_sequence(raw_seq, window=9, polyorder=3)
        smooth_target_seq = create_height_corrected_target(smooth_seq)
        smooth_out_path = os.path.join(OUT_DIR, f"{base}_smooth_target.npy")
        np.save(smooth_out_path, smooth_target_seq)
        print(f"Saved smooth target → {smooth_out_path}")
        export_unity_csv(smooth_target_seq,
                         os.path.join(OUT_DIR, f"{base}_smooth_target.csv"))
       # -----------------------------------------------

    print("\nDone processing all keypoint files.")

    # IF you want to visualize the output
    vis = PoseViser(fps=30)
    raw = np.load("./data/processed/Plie_05_target.npy")
    print(raw.shape)
    vis.play_sequence(raw)


if __name__ == "__main__":
    main()
