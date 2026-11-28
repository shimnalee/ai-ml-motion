# 3D Motion Data Post-Processing (BlazePose)

AI & ML 수업 Assignment 02 코드입니다.
기말 프로젝트 영상(발레 동작과 닮은 운동 동작 3쌍, 6개 클래스 × 5개 영상)에서 3D 모션 데이터를 추출하고 후처리합니다.

| 발레 동작 | 닮은 동작 |
|---|---|
| Plie (플리에) | WideSquat (와이드 스쿼트) |
| BalletJump (소테 계열 점프) | JumpingJack (점핑잭) |
| Tendu (탄듀) | ShuffleDance (셔플 댄스) |

## 파일 구성

| 파일 | 내용 |
|---|---|
| `scripts/p1_create_raw_keypoints.py` | YouTube 영상을 내려받아 MediaPipe BlazePose로 3D 키포인트(관절 33개)를 추출합니다. |
| `scripts/p1_2_post_processing.py` | 제공된 후처리(높이 보정)를 수정 없이 적용합니다. |
| `scripts/p1_2_smoothing.py` | 제공된 후처리에 Savitzky-Golay 스무딩(떨림 보정)을 추가한 버전입니다. (Bonus) |
| `utils/viser_test.py` | viser로 모션을 3D 시각화합니다. |
| `environment.yml` | 실행 환경입니다. |

## 실행 순서

```bash
conda env create -f environment.yml
conda activate ai_ml_final

# 1. 3D 키포인트 추출 → data/raw_keypoints/*.npz
python scripts/p1_create_raw_keypoints.py

# 2. 제공된 후처리 (높이 보정) → data/processed/*_raw.npy, *_target.npy, *_target.csv
python scripts/p1_2_post_processing.py

# 3. (Bonus) 후처리 + 떨림 보정 → 위 결과 + *_raw.csv, *_smooth_target.npy, *_smooth_target.csv
python scripts/p1_2_smoothing.py
```

- 사용한 YouTube 영상 30개의 링크는 `p1_create_raw_keypoints.py`의 주석에 클래스별로 정리되어 있습니다.
- 추출은 클래스마다 `url_list`에 링크 5개를 넣어 실행했고, 결과 파일은 `클래스_번호` 형식(예: `Plie_01`)으로 이름을 바꿔 사용했습니다.
- `data/` 폴더(영상과 추출 데이터)는 용량과 저작권 문제로 저장소에 포함하지 않았습니다.

## 후처리 방법

**제공된 높이 보정**
1. 프레임마다 두 발끝(31, 32) 중 낮은 쪽의 y값을 그 프레임의 바닥으로 정합니다.
2. 모든 관절의 y값에서 바닥값을 빼서 발끝을 y = 0에 맞춥니다.
3. 바닥 아래(y < 0)로 내려간 값은 0으로 바꿉니다.

**추가한 떨림 보정 (Bonus)**
- 높이 보정 전에 관절 좌표마다 시간축으로 Savitzky-Golay 필터(window = 9, polyorder = 3)를 적용합니다.
- 발끝 떨림을 먼저 줄인 뒤 높이 보정을 적용하므로, 발끝 떨림이 몸 전체로 전달되는 문제가 줄어듭니다.

## 시각화 (Bonus)

후처리된 `*_target.csv`, `*_smooth_target.csv`를 Unity(BlazeDataExtraction 스크립트)로 불러와 캐릭터에 적용해 재생했습니다.
