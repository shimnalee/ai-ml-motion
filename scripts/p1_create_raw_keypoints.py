# scripts/download_and_extract.py

import re
import os
import sys
import cv2
import numpy as np
import pandas as pd
from pytubefix import YouTube
import mediapipe as mp
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_VIDEO_DIR = os.path.join(ROOT, "data", "raw_videos")
RAW_KEYPOINT_DIR = os.path.join(ROOT, "data", "raw_keypoints")
RAW_TEST_DIR = os.path.join(ROOT, "data", "test_keypoints")

os.makedirs(RAW_VIDEO_DIR, exist_ok=True)
os.makedirs(RAW_KEYPOINT_DIR, exist_ok=True)

mp_pose = mp.solutions.pose
pose_model = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=2,
    smooth_landmarks=True,
    enable_segmentation=False,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

def download_youtube(url):
    yt = YouTube(url)
    name = re.sub(r'[\\/:*?"<>|]', '_', yt.title).replace(" ", "_")
    filepath = f"{RAW_VIDEO_DIR}/{name}.mp4"
    yt.streams.filter(file_extension='mp4').first().download(
        output_path=RAW_VIDEO_DIR,
        filename=f"{name}.mp4"
    )
    print(f"🎬 Downloaded → {filepath}")
    return filepath, name


def extract_3d_keypoints(video_path, dir_path =RAW_KEYPOINT_DIR, name ="Data"):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    pose_rows = []

    pbar = tqdm(total=total_frames, desc="Extracting BlazePose 3D",
                ascii=True,          # unicode 막대 → ASCII 막대로 변경
                dynamic_ncols=False,  # 윈도우 콘솔 버그 방지,
                disable=True
                )
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = pose_model.process(rgb)

        if res.pose_world_landmarks:
            for i, lm in enumerate(res.pose_world_landmarks.landmark):
                pose_rows.append({
                    "frame": frame_idx,
                    "landmark": i,
                    "x": lm.x,
                    "y": -lm.y,      # flip for unity-like coords
                    "z": lm.z,
                    "visibility": lm.visibility,
                })

        frame_idx += 1
        pbar.update(1)
    cap.release()
    pbar.close()

    df = pd.DataFrame(pose_rows)

    # extract local positions from pelvis


    out_path = f"{dir_path}/{name}.npz"
    np.savez(out_path, data=df.to_numpy())
    print(f"📌 Saved 3D keypoints → {out_path}")

def main():
    # ---------------------------------------------------------------
    # 사용한 YouTube 영상 (클래스당 5개, 총 30개)
    # ---------------------------------------------------------------
    # [Plie]
    # Plie_01 : https://www.youtube.com/shorts/hDzxsmHSFa0
    # Plie_02 : https://www.youtube.com/shorts/L6NW-jQGSKY
    # Plie_03 : https://www.youtube.com/shorts/-LoplkcHF6M
    # Plie_04 : https://www.youtube.com/shorts/iJLRd4iS3N4
    # Plie_05 : https://www.youtube.com/shorts/YEvNGDxH41I
    #
    # [WideSquat]
    # WideSquat_01 : https://www.youtube.com/shorts/EYRLz1th1L8
    # WideSquat_02 : https://www.youtube.com/shorts/YMV_SbBmwWs
    # WideSquat_03 : https://www.youtube.com/shorts/S2250XoArYE
    # WideSquat_04 : https://www.youtube.com/shorts/qAqAwEuB0Hs
    # WideSquat_05 : https://www.youtube.com/shorts/5-MjZ5REz7Q
    #
    # [BalletJump] (échappé sauté)
    # Saute_01 : https://www.youtube.com/shorts/IOSqBuamEt0
    # Saute_02 : https://www.youtube.com/shorts/dUzs39-nNDk
    # Saute_03 : https://www.youtube.com/shorts/Xd5xQrDBjj0
    # Saute_04 : https://www.youtube.com/shorts/HiGrOdJgB4U
    # Saute_05 : https://www.youtube.com/shorts/oTzHQjoGD8k
    #
    # [JumpingJack]
    # JumpingJack_01 : https://www.youtube.com/shorts/yg3KQQn3QWg
    # JumpingJack_02 : https://www.youtube.com/shorts/bT2iY8IjEU0
    # JumpingJack_03 : https://www.youtube.com/shorts/vjKGK90UJHQ
    # JumpingJack_04 : https://www.youtube.com/shorts/636lhyuvN-4
    # JumpingJack_05 : https://www.youtube.com/shorts/izwkDMohWEU
    #
    # [Tendu]
    # Tendu_01 : https://www.youtube.com/shorts/iUyobmjBQsk
    # Tendu_02 : https://www.youtube.com/shorts/XmRE-UnPBZg
    # Tendu_03 : https://www.youtube.com/shorts/4DML6kWpu2c
    # Tendu_04 : https://www.youtube.com/shorts/hl_s2-PH7_Y
    # Tendu_05 : https://www.youtube.com/shorts/lf-XG6A2pQU
    #
    # [ShuffleDance]
    # ShuffleDance_01 : https://www.youtube.com/shorts/1h3Z2fhLz-s
    # ShuffleDance_02 : https://www.youtube.com/shorts/qNV0kBoqBWc
    # ShuffleDance_03 : https://www.youtube.com/shorts/2Dw0SVAVdfo
    # ShuffleDance_04 : https://www.youtube.com/shorts/jSW51HNqrcs
    # ShuffleDance_05 : https://www.youtube.com/shorts/TSPN3xg7Rww
    # ---------------------------------------------------------------
    # url_list=["https://www.youtube.com/shorts/IOSqBuamEt0", 
              # "https://www.youtube.com/shorts/dUzs39-nNDk", 
              # "https://www.youtube.com/shorts/Xd5xQrDBjj0",
              # "https://www.youtube.com/shorts/HiGrOdJgB4U", 
              # "https://www.youtube.com/shorts/oTzHQjoGD8k"]
    # for url in url_list:
        # video_path, name = download_youtube(url)
        # extract_3d_keypoints(video_path, RAW_KEYPOINT_DIR, name)
        # # Optional : Diverse Types of Data
    # ---- 테스트 영상 (학습에 쓰지 않음) ----
    TEST_VIDEO_DIR = os.path.join(ROOT, "data", "test_videos")
    os.makedirs(RAW_TEST_DIR, exist_ok=True)

    # 1) test_videos 폴더의 영상 6개 (직접 찍은 5개 + 셔플댄스)
    #    추출 완료. 다시 뽑을 때만 아래 4줄의 주석을 해제
    # for file in sorted(os.listdir(TEST_VIDEO_DIR)):
    #     if file.endswith(".mp4"):
    #         name = file.replace(".mp4", "")
    #         extract_3d_keypoints(os.path.join(TEST_VIDEO_DIR, file), RAW_TEST_DIR, name)

    # 2) 셔플댄스 (YouTube, 학습 영상과 다른 크리에이터)
    #    처음 한 번만 내려받아 test_videos/Test_ShuffleDance.mp4로 옮겼고, 이후에는 위 1)에서 함께 처리됨
    # video_path, _ = download_youtube("https://www.youtube.com/shorts/TvPN2fHF3O4")
    # extract_3d_keypoints(video_path, RAW_TEST_DIR, "Test_ShuffleDance")

    # ---- 실험 3: 가장 긴 Plie_05(조각 219개)를 짧은 영상으로 교체 ----
    #    기존 Plie_05 : https://www.youtube.com/shorts/YEvNGDxH41I (3302프레임)
    #    새 Plie_05   : data/raw_videos/Plie_05_new.mp4 (358프레임)
    extract_3d_keypoints(os.path.join(RAW_VIDEO_DIR, "Plie_05_new.mp4"), RAW_KEYPOINT_DIR, "Plie_05")

if __name__ == "__main__":
    main()
