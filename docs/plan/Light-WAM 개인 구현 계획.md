# Light-WAM 백본·액션 헤드 구현 계획 (개인)

**기간:** 2026년 12월 11일–2027년 1월 20일  
**구현 완료:** 2027년 1월 13일  
**최종 검증 완료:** 2027년 1월 20일  
**휴가:** 2026년 12월 21–27일, 작업 배정 없음

## 구현 범위

Light-WAM에서 VAE 인코더 뒤쪽 전체를 vAi로 구현한다. 컨텍스트 인코더, DiT 백본과 어댑터, 액션 헤드가 대상이다. VAE를 제외한 가중치 변환과 원본 PyTorch 대비 검증도 맡는다.

| 구분 | 규격 |
|---|---|
| 입력 | `inLatent`: VAE latent `[1,16,1,28,56]` (VAE 담당 제공), `inContext`: 텍스트 임베딩 `[128,4096]` (사전 계산, 0으로 padding), `inState`: 정규화된 로봇 상태 `[8]` |
| 출력 | `outActions`: 액션 청크 `[1,32,7]`, **역정규화 전** 값. 역정규화와 그리퍼 처리는 Net 밖에서 한다 |
| Net | 개발 중에는 테스트용 `PolicyNet`(`policy-net.h`)만 만든다. 중간값은 `tap`으로 시작하는 출력으로 내보낸다. 1/10에 VAE 담당의 `VaeNet`과 합쳐 최종 Net(`net.h`, 탭 없음)을 만든다 |
| 연동 경계 | latent를 받아 패치 임베딩부터 처리한다. 2×2 패치 기준 토큰 392개(14×28 격자) |
| 검증 기준 | 같은 입력과 가중치로 PyTorch FP32 출력과 비교 |

Net 나누기, 파일 위치, 이름 규칙, 테스트 구조는 VAE 담당과 같이 쓰는 "Light-WAM 구현 협업 정리"(12/12)를 따른다. 이미지 전처리, 상태 정규화, 액션 역정규화, 그리퍼 처리는 Net 밖(`demo.cpp`, Python 래퍼)에서 한다(vAi 규칙).

**맡는 일**

- RoPE: 새 노드 대신 기존 RoPE의 Grid2D 방식에 Wan 주파수 직접 지정(아래 "RoPE 구현 방식")
- 모델 그래프: 컨텍스트 인코더, DiT 백본(블록 0–24), 어댑터 3개, 액션 헤드
- 가중치 변환(VAE 제외): LoRA 병합, AdaLN 접어 넣기, RoPE용 q·k 쌍 재배열, 상수 생성(pooler query 투영, step 임베딩 표)
- 텍스트 임베딩 준비, 로봇 상태 전처리, 액션 후처리(모두 Net 밖, `demo.cpp`와 Python 래퍼)
- 원본 실행과 중간값 저장(공용 정답 데이터), 블록별 값 범위 측정
- 테스트(`python/tests/models/lightwam/`): `test_convertor_policy.py`, `test_rope_wan.py`, `test_policy.py`, `test_action_head.py`
- PR 정리. 변환 스크립트는 `<배포명>-weights-convertor.py`로 낸다. 정답지 만드는 스크립트와 가중치·정답지 파일은 PR에 넣지 않는다

**VAE 담당에게 넘긴 공용 작업:** 이미지 전처리, 원본 비교 스크립트, 전체 파이프라인의 FP16 확인과 속도 측정. 데모는 1/13에 진행 상황을 보고 정한다.

## 원본 코드 확인 결과 (12/11)

[Light-WAM 코드](https://github.com/L1ziang/Light-WAM)(commit `db7d05e`)와 libero_10 체크포인트 설정으로 확인했다. 파일 경로는 원본 저장소 기준이다.

### 전체 흐름

추론은 `LightWAM.infer_action` → `_predict_state_fusion_action_from_observation`(`src/lightwam/models/wan22/lightwam.py`)이다. 노이즈 입력과 반복 루프가 없는 **단일 결정론적 forward**다.

1. 관측 이미지 → VAE → latent `[1,16,1,28,56]`. 액션 경로에서는 latent 다운샘플을 하지 않는다(`apply_video_latent_downsample_to_action_branch: false`).
2. 컨텍스트: 텍스트 `[128,4096]` 뒤에 `proprio_encoder`(`Linear(8→4096)`)로 만든 상태 토큰을 붙여 `[129,4096]`. 이것을 `text_embedding`(`Linear(4096→1536)` → GELU tanh → `Linear(1536→1536)`)에 통과시켜 `[129,1536]`.
3. 패치 임베딩 `Conv3d(16→1536, kernel=stride=(1,2,2))` → `(f h w)` 순서로 평탄화 → `[392,1536]`.
4. DiT 블록 30개를 실행하고, 블록 8·16·24 **뒤**(0부터 센 번호)에 어댑터를 적용한다.
5. 액션 헤드가 어댑터를 거친 토큰(`adapted`) 3개 층을 받아 `[32,7]`을 출력한다.

### 백본 (Wan2.1-T2V-1.3B)

| 항목 | 확인한 값 |
|---|---|
| 구조 | dim 1536, head 12×128, FFN 8960, 블록 30, eps 1e-6 |
| 블록 순서 | `x += gate_msa·SA(LN1(x)·(1+scale_msa)+shift_msa)` → `x += CA(LN3(x), ctx)` → `x += gate_mlp·FFN(LN2(x)·(1+scale_mlp)+shift_mlp)`. cross-attention에는 gate가 없다 |
| 정규화 | `norm1`·`norm2`는 affine 없음, `norm3`는 affine 있음(eps 1e-6). q·k RMSNorm은 전체 1536차원에 걸고 float32로 계산한 뒤 원래 dtype으로 돌리고 weight를 곱한다 |
| 활성화 | FFN과 `text_embedding` 모두 GELU tanh 근사 |
| 타임스텝 | 관측 프레임은 항상 t=0(`token_timesteps[:,0,:]=0`). `t_mod = time_projection(time_embedding(sinusoid(256, 0)))`가 상수이므로 블록별 `modulation + t_mod`를 미리 계산할 수 있다 |
| AdaLN 정밀도 | 원본 Wan과 달리 Light-WAM은 modulation을 float32 autocast 없이 모델 dtype(BF16)으로 계산한다 |
| self-attention mask | `first_frame_causal`이지만 프레임이 1개라 전부 True. mask 없음과 같다 |
| cross-attention mask | `encode_prompt`가 mask를 모두 1로 만든다. padding된 0 토큰(`text_embedding` bias를 거쳐 0이 아님)과 상태 토큰까지 129개를 모두 본다 |
| RoPE | `precompute_freqs_cis_3d(128)`: f 44, h 42, w 42차원(22·21·21쌍). 축마다 `θ^(-2i/d_axis)`, θ=10000. 인접 쌍 복소 곱(`view_as_complex`)을 float64로 계산. cross-attention에는 RoPE가 없다 |
| LoRA | 30개 블록 모두, self/cross-attn의 q·k·v·o와 `ffn.0`·`ffn.2`. rank 64, alpha 128, **scale 2.0**(`up·down·scale`). 병합: `W' = W + 2.0·up·down` |
| 어댑터 | `x + up(GELU_tanh(down(LN(x))))`, LN은 affine 있음(eps 1e-6), 1536→256→1536, scale 1.0. 출력이 다음 블록 입력이 된다 |
| 블록 25–29 | 실행되지만 결과를 쓰지 않는다(`forward_backbone`의 반환값을 버리고 어댑터 캐시만 읽음). **구현하지 않는다** |
| Wan 출력 head | 액션 경로에서 호출하지 않는다(`post_dit` 미사용). **구현하지 않는다** |

### 액션 헤드 (StateFusionActionExpert, 약 351M)

`src/lightwam/models/wan22/state_fusion_action_expert.py`. 설정은 `feature_sources: [adapted]`, `token_pooling_type: learned_query`, query 16개, head 8개, `merge_dim: null`이다.

| 단계 | 구조 | 비고 |
|---|---|---|
| 층별 pooling (×3) | LN(1536, eps **1e-5**) → `nn.MultiheadAttention`(query 16개 학습값, head 8×**192**) → `softmax(query_merge_logits)` 가중합(16→1) → LN(1536) | Q 투영은 상수라 미리 계산. 가중합은 out_proj 앞으로 옮길 수 있다 |
| 층별 압축 (×3) | LN(1536) → `Linear(1536→4608)` → GELU tanh → `Linear(4608→4608)` | 4608은 압축기 출력 폭이다 |
| 융합 | 3개 연결 `[13824]` → LN → `Linear(13824→6144)` → residual MLP 1개(LN → Linear → GELU tanh → Linear, +x) | |
| step 임베딩 | `step_pos_proj(sinusoid(256, 0..31))` `[32,6144]`를 더함 | 입력과 무관한 상수. **표로 미리 계산**해 약 39M 파라미터를 뺀다 |
| 출력 | LN(6144) → `Linear(6144→6144)` → GELU tanh → `Linear(6144→7)` | step마다 같은 가중치 |

액션 헤드의 LayerNorm은 모두 PyTorch 기본값 eps 1e-5다. 백본(1e-6)과 다르다.

### 입력 준비와 후처리 (LIBERO 평가 코드)

`experiments/libero/eval_libero_single.py`, `libero_utils.py` 기준이다.

| 항목 | 확인한 값 | 담당 |
|---|---|---|
| 텍스트 | umT5 출력 128토큰, 실제 길이 뒤는 0, mask 전부 1. LIBERO용 캐시(`*.t5_len128.wan21t2v13b.pt`)가 공개되어 있어 umT5를 돌리지 않아도 된다. **캐시의 `mask` 필드는 실제 길이만 1이다.** padding 위치를 0으로 만든 뒤 mask는 버리고 전부 1로 쓴다(`RobotVideoDataset`과 `encode_prompt`가 그렇게 한다) | 나 |
| 로봇 상태 | `[eef_pos(3), quat2axisangle(eef_quat xyzw)(3), gripper_qpos(2)]` → `dataset_stats.json`으로 min/max 정규화 | 나 |
| 액션 | min/max 역정규화 → 그리퍼(마지막 차원)만 `×2−1`로 [0,1]을 [-1,1]로 바꿈 → 부호 반전(`invert_gripper_action`, 학습 데이터의 0=닫힘·1=열림을 시뮬레이터의 -1=열림·+1=닫힘으로) → `sign()`으로 이진화(`binarize_gripper: true`). 앞 6차원(eef 변화량)은 역정규화만 한다. 32개 중 10개 실행 후 다시 추론(`replan_steps: 10`) | 나 |
| 이미지 | agentview와 wrist를 각각 상하좌우 뒤집음(`[::-1, ::-1]`) → 카메라별 224×224 Resize → [agentview \| wrist] 가로 연결 → [-1,1] 정규화 | VAE 담당 |
| 정밀도 | 평가는 BF16(`mixed_precision: bf16`)으로 돌린다 | 공동 |

**아직 확인할 것:** 텍스트 캐시가 `encode_prompt` 출력과 같은지(0 padding 포함), min/max 정규화의 출력 범위와 `delta_action_dim_mask`가 추론에 영향을 주는지. latent 정규화는 VAE `encode` 안에서 적용된다(12/13 확인).

## 기준 실행과 변환 검증 결과 (12/12–12/13)

LIBERO-10 데이터셋에서 작업마다 관측 1개(에피소드 약 40% 지점), 모두 10개로 원본을 FP32와 BF16으로 실행했다. 결과는 `~/Documents/Light-WAM/data/dumps/libero_10/`에 있다.

### 기준 실행 조건

- **SDPA는 math 백엔드만 쓰고 TF32를 끈다.** 이 GPU(RTX 5090 Laptop, sm_120)에서 torch 2.7.1의 mem-efficient SDPA 커널은 틀린 값을 내고 실행마다 결과가 달라진다(8토큰 단위로 최대 0.32 차이). math 백엔드로 바꾸면 반복 실행 결과가 비트 단위로 같다.
- 블록 25–29를 빼고 실행해도 액션이 비트 단위로 같다. 블록 0–24만 구현해도 된다는 것을 실행으로 확인했다.

### FP16 값 범위

| 항목 | 최대 절댓값 | FP16 한계(65504) 대비 |
|---|---|---|
| residual stream (블록 0–24, 어댑터) | 427 | 0.65% |
| 전체 중간 텐서 (액션 헤드 `step_tokens`) | 1868 | 2.9% |
| 변환한 가중치 (LoRA 병합, AdaLN 접은 뒤) | 2.18 | — |

10개 관측 모두 FP16 범위를 넘는 값이 없다. 실제 이미지라 합성 입력(45)보다 약 10배 크지만 여유가 충분하다.

### 변환 가중치 검증

`convert_weights.py`로 만든 가중치만 써서 vAi 방식(affine 없는 LN, 반쪽 분할 RoPE, 접은 AdaLN, merge를 `pool.o` 앞으로 옮긴 pooler)으로 forward를 다시 계산하고 원본 덤프와 비교했다(`verify_converted.py`).

| 계산 방식 | 최종 액션 상대 오차 (10개 중 최대) |
|---|---|
| FP32 | 4.4e-6 |
| FP16 연산, residual FP32 | 2.8e-3 |
| **FP16 연산, residual FP16** | **2.1e-3** |

- 변환은 정확하다. 블록 단위에서도 FP32 상대 오차는 2.5e-6 이하다.
- **residual stream도 FP16으로 둔다.** FP32로 둬도 오차가 줄지 않는다. Gemma3처럼 residual만 FP32로 두는 처리는 필요 없다.
- 중간 단계 중에는 블록 19가 자주 가장 크다(최대 6.6e-3). vAi 구현 후 오차를 볼 때 먼저 확인할 곳이다.

### 허용 오차 기준 (원본 FP32 대 BF16)

원본은 BF16으로 학습하고 평가한다. 원본 자신의 BF16 실행이 FP32에서 벌어지는 만큼을 허용 오차의 하한으로 쓴다.

| 단계 | 상대 오차 최대 | 중앙값 |
|---|---|---|
| VAE latent | 6.5e-2 | 4.9e-2 |
| 블록 출력 (0–24) | 1.4e-2 ~ 5.7e-2 | 1.0e-2 ~ 2.9e-2 |
| 액션 헤드 pooling | 9.5e-3 ~ 2.8e-2 | 6.3e-3 ~ 1.9e-2 |
| **최종 액션** | **1.7e-2** | **7.0e-3** |

**판정 기준(제안):**

- **최종 액션:** PyTorch FP32 대비 상대 오차 7e-3(BF16 중앙값) 이하면 통과, 1.7e-2(BF16 최대)를 넘으면 실패. 그 사이는 단계별로 원인을 본다.
- **중간 단계:** 단계별 BF16 최대값 이하. 단계별 값은 `summary.json`에 있다.

FP16 미리보기의 액션 오차(2.1e-3)는 이 기준보다 3–8배 작다.

### 원본 동작 확인 (데이터셋 정답 액션과 비교)

- 실제로 실행하는 앞 10스텝의 위치·회전 평균 오차는 0.007–0.028이다(정답 크기 0.08–0.18).
- 그리퍼 부호 일치율은 32스텝 전체 기준 0.31–1.0이다. 낮은 관측은 잡기·놓기 직전 프레임이라 전환 시점이 어긋난 것이다. 원본 자체의 동작이므로 vAi 검증 기준에는 넣지 않는다.

### 도구 (`models/experimental/lightwam/tools/`)

| 파일 | 역할 | 저장소 |
|---|---|---|
| `extract_libero_obs.py` | LeRobot 데이터셋에서 관측(이미지 2개, 상태, 작업 문장, 정답 액션 32개)을 npz로 추출 | 로컬만 |
| `dump_reference.py` | 원본을 FP32/BF16으로 실행해 단계별 중간값, 값 범위, 가중치 최대값 저장. 반복 실행·블록 25–29 제거 확인 옵션 | 로컬만 |
| `summarize_dumps.py` | FP32 대 BF16 단계별 오차, 값 범위, 정답 액션 비교를 한 번에 정리 | 로컬만 |
| `convert_weights.py` | 체크포인트 `.pt`에서 vAi용 FP32 safetensors(674개 텐서, 5.9GB)와 `config.json` 생성 | 포함 |
| `verify_converted.py` | 변환한 가중치만으로 forward를 다시 계산해 덤프와 비교. FP32/FP16, residual dtype 선택 | 포함 |
| `check_vai_nodes.py` | vAi 노드(pooler MHA, RoPE, affine 없는 LN)를 GPU에서 단위 확인 | 포함 |

정답지 만드는 스크립트 3개("로컬만")는 협업 정리 문서에 따라 PR에 넣지 않는다. 같은 경로에 두되 git 추적에서 뺐다. VAE 담당이 정답지를 다시 만들 때는 따로 전달한다.

## 실제 작업 흐름

vAi 변환은 PyTorch 모델을 뜯어 vAi 노드로 다시 조립하고, 숫자가 같은지 확인하는 일이다. 시간은 코드 작성에 30%, 맞추기와 디버깅에 70% 정도 든다.

1. **원본 분석 (Python, 완료):** hook으로 층별 중간값과 최대 절댓값을 저장한다. SDPA는 math 백엔드로 고정한다.
2. **가중치 변환 (Python, 완료):** `.pt` 체크포인트 하나에 필요한 가중치가 모두 있다(동결된 Wan 가중치는 Wan FP32 파일을 BF16으로 반올림한 값과 같다). Wan DiT safetensors는 필요 없다. LoRA 병합, AdaLN 접어 넣기, RoPE용 q·k 쌍 재배열, 상수 계산을 float64로 하고 FP32 safetensors로 저장한다. FP16 변환은 vAi 로더가 읽을 때 한다(`Tensor(SafetensorRef, Dtype)`). 변환한 가중치로 forward를 다시 계산해 결과가 같은 것을 확인했다.
3. **RoPE 주파수 지정:** 기존 `Rope`/`Attention`의 `freqs` 슬롯을 Wan 주파수로 덮어쓴다. 필요하면 `Config`에 `freqs` override 옵션만 추가한다.
4. **그래프 조립:** `PolicyNet`(`policy-net.h`)에 기존 노드로 DiT 블록 1개를 정의하고, 맞으면 25개까지 쌓은 뒤 어댑터와 액션 헤드를 붙인다. 액션 헤드는 원본에서 저장한 `adapted` 토큰으로 따로 먼저 맞춘다.
5. **맞추기:** 같은 입력으로 vAi 중간값을 PyTorch 저장값과 비교하고, 어긋난 층을 찾아 범위를 좁힌다.
6. **실행 코드 (C++):** Net 밖의 `demo.cpp`에 입력 읽기, 로봇 상태 전처리, 액션 후처리를 붙인다. Python 래퍼에도 같은 처리를 둔다.

### RoPE 구현 방식

- **Grid2D 방식으로 정했다(12/13 확인).** vAi의 Grid2D는 반쪽 분할 회전에서 앞쪽 32쌍을 토큰의 행 위치로, 뒤쪽 32쌍을 열 위치로 돌린다. 앞쪽에 h 21쌍과 프레임 11쌍, 뒤쪽에 w 21쌍과 프레임 11쌍을 넣고, 프레임 쌍은 주파수를 0으로 둔다(프레임이 1개라 원본에서도 회전하지 않는다). 위치 버퍼가 필요 없고 `setGridWidth(28)`만 하면 된다. 실제 덤프의 q·k로 확인했다.
- MRoPE(축 interleaved, section h=21, w=21)도 개수는 맞지만 토큰마다 (t, h, w) 위치 버퍼를 따로 만들어야 한다. `convert_weights.py`는 12/13에 Grid2D 배치로 바꿨다(`config.json`의 `layout.rope`: `pos_type: grid2d`, `grid_width: 28`). 다시 변환한 가중치로 관측 10개를 재검증해 FP32 5.2e-6, FP16 2.3e-3 이내를 확인했다.
- 가중치 변환에서 self-attention의 q·k 출력 행과 `norm_q`·`norm_k` 가중치를 쌍 단위로 재배열해, 원본 쌍 j를 같은 축의 vAi 슬롯으로 옮긴다. 전체 차원 RMSNorm은 재배열해도 값이 같다.
- `freqs` 슬롯을 재배열 순서대로 채운 Wan 주파수로 덮어쓴다(프레임 쌍은 0).
- 원본은 float64, vAi는 float32로 회전한다. 덤프의 `q_rope`·`k_rope`와 비교해 FP32 상대 오차 1.7e-6, FP16 4.5e-4를 확인했다.

### AdaLN 접어 넣기

- 블록별 `modulation + t_mod`는 상수다. `LN(x)·(1+scale)+shift → Linear`는 `W' = W·diag(1+scale)`, `b' = W·shift + b`로 바꾸고 LayerNorm은 affine 없이 둔다.
- gate(`gate_msa`, `gate_mlp`)는 self-attn `o`와 `ffn.2`의 행과 bias에 곱한다. LoRA 병합 뒤에 접는다.
- residual add는 Linear의 residual 연결로 처리한다.
- 접은 가중치의 최대 절댓값은 2.18로 FP16 범위 안이다(변환 도구에서 확인).

### 컨텍스트 계산 줄이기 (선택)

텍스트 128토큰 부분의 `text_embedding`과 블록별 cross-attention K·V는 작업 문장이 같으면 변하지 않는다. 상태 토큰 1개 부분만 매번 계산하고 이어 붙이면 된다. 우선 전체를 매번 계산해 맞춘 뒤, 시간이 남으면 적용한다.

## 먼저 확인할 것

| 확인 항목 | 결과 / 확인 방법 | 상태 |
|---|---|---|
| 체크포인트 step 일치 | `step_080000.pt`로 통일(12/16 VAE 담당 동의). VAE는 `Wan2.1_VAE.pth`를 써서 영향이 없다. 기존 덤프와 변환 가중치를 그대로 쓴다 | 확인됨 |
| latent 규격 | `[16,28,56]` CHW, FP16, 정규화는 `VaeNet` 안. 정답지는 FP32(12/16 VAE 담당 동의) | 확인됨 |
| 정답지 형식과 키 이름 | 협업 정리 문서는 `golden/<샘플>/policy.{fp32,bf16}.safetensors`, 키는 `in`·`tap`·`out`으로 시작. 지금 덤프는 `<관측>_fp32/tensors.safetensors`, 키는 `단계.세부`. 협업 문서 형식으로 맞추거나 변환한다. 경로는 `LIGHTWAM_GOLDEN`, `LIGHTWAM_CKPT` | 12/16 전 |
| 실행되는 블록 수 | 30개 실행, 액션에는 0–24만 영향 | 확인됨 |
| 어댑터·헤드 블록 번호 | 0부터, 블록 8·16·24 뒤 | 확인됨 |
| 헤드가 가져가는 텐서 | 어댑터를 거친 토큰(`adapted`)만 | 확인됨 |
| AdaLN에 들어가는 값 | t=0 고정, 상수 | 확인됨 |
| 텍스트 padding 길이, 상태 토큰 위치 | 128 + 상태 1 = 129, 상태 토큰은 padding 뒤 | 확인됨 |
| 액션 청크 길이와 차원 | 32×7, 상태 8차원 | 확인됨 |
| 액션 헤드가 결정론적인지 | 단일 forward, seed 불필요 | 확인됨 |
| Wan 출력 head 사용 여부 | 사용 안 함 | 확인됨 |
| 액션 헤드 차원 | 위 표 | 확인됨 |
| LoRA rank, alpha, scale | 64, 128, 2.0 | 확인됨 |
| RoPE 방식 | 22·21·21쌍, 인접 쌍 회전 | 확인됨 |
| 정규화 세부 | 위 표. 헤드는 eps 1e-5 | 확인됨 |
| 패치 임베딩과 토큰 순서 | Conv3d (1,2,2), `(f h w)` 순서 | 확인됨 |
| 블록별 activation·가중치 최대값 | residual 427, 전체 텐서 1868, 가중치 2.18. **residual FP16으로 결정** | 확인됨 |
| 실행 결정성 | SDPA math 백엔드에서 반복 실행 비트 단위 동일 | 확인됨 |
| 허용 오차 기준 | FP32 대 BF16 차이로 정함(위 "허용 오차 기준") | 확인됨, VAE 담당과 합의 필요 |
| 텍스트 캐시와 `encode_prompt` 일치 | 같은 문장으로 둘을 비교 | 12/13 |
| 상태·액션 정규화 세부 | `normalizer.py`의 min/max 출력 범위, `delta_action_dim_mask` 적용 여부 | 12/14 주 초 |
| latent 정규화 위치와 규격 | 정규화는 VAE 안에서 적용(확인됨). dtype, 축 순서는 VAE 담당과 합의(통합 계획 "논의 내용") | 12/13 |
| pooler MHA head dim 192 | NVIDIA에서 실행 확인. 8×192, query 16개 → key 392개, FP16 상대 오차 7.3e-4(`check_vai_nodes.py`) | 확인됨 |
| RoPE 주파수 덮어쓰기 | 생성 뒤 `freqs` 슬롯에 넣으면 된다. Grid2D 방식으로 실제 덤프의 q·k에서 FP32 1.7e-6, Attention이 Q를 직접 돌릴 때도 같다 | 확인됨 |
| affine 없는 LayerNorm | `scale`은 필수 슬롯이라 1로 채우고 `shift`는 생략한다. FP16 상대 오차 6.4e-4 | 확인됨 |

**vAi 쪽 확인 결과**

| 항목 | 결과 |
|---|---|
| q와 kv 길이가 다른 cross-attention | 지원한다. mask를 지정하지 않으면 전체 key를 본다. GR00T의 `KvProjection`(`models/experimental/gr00t17/groups/action-dit.h`)을 참고한다 |
| GELU tanh 근사 | `ActType::GeluTanh`가 있다 |
| 전체 차원 RMSNorm | 마지막 축 기준이라 `[392,1536]`에 바로 적용된다 |
| affine 없는 LayerNorm | shift는 선택 사항이다. scale을 1로 채우면 되는지 로더에서 확인한다 |
| BF16 | 지원하지 않는다(`Fp32`/`Fp16`만). 원본 가중치는 FP32(Wan safetensors)와 BF16(체크포인트)이 섞여 있으므로 FP32로 모아 처리한다 |
| FP32 residual 전례 | Gemma3가 residual stream을 FP32로 둔다(`models/production/gemma3/net.h`). Light-WAM은 FP16으로 충분해 쓰지 않는다 |
| safetensors 읽기 | `vai::Checkpoint`가 F32/F16/BF16을 읽고 로드할 때 dtype을 바꾼다. 변환 결과를 FP32로 저장해도 된다 |
| 코드 규칙 | 최근 `ModelConfig` 통일 커밋(675fcba) 규칙을 따른다 |
| GPU 선택 | Vulkan에 Intel iGPU, NVIDIA, llvmpipe가 보이고 eva가 stdin으로 고르게 한다. NVIDIA를 고른다 |

## 개발 환경 (12/11 구성)

| 항목 | 내용 |
|---|---|
| 장비 | RTX 5090 Laptop 24GB, RAM 62GB, 16코어, 여유 디스크 약 960GB |
| 원본 코드 | `~/Documents/Light-WAM` (MIT 라이선스) |
| 원본 가중치 | `checkpoints/Wan-AI/Wan2.1-T2V-1.3B`(DiT, VAE, tokenizer), `checkpoints/lightwam/lightwam_libero_10`(체크포인트 `step_080000.pt`, `config.yaml`, `dataset_stats.json`). VAE 담당과 이 step으로 통일했다(12/16) |
| VAE 정답지 | `~/Documents/Light-WAM/data/golden/libero_10/`(관측 10개, `vae.{fp32,bf16}.safetensors`, `README.md`, `SHA256SUMS`), 공유용 zip은 `data/golden/lightwam_vae_golden_libero_10.zip`(13MB). 기준 덤프에서 `input.image`·`vae.latent`만 뽑았다 |
| 텍스트 캐시 | `data/text_embeds_cache` (LIBERO) |
| Python | `.venv` (Python 3.10, torch 2.7.1+cu128, 원본 버전 고정). 기준 실행은 SDPA math 백엔드, TF32 끔 |
| 관측·덤프 | `data/obs/libero_10`(관측 30개), `data/dumps/libero_10`(FP32·BF16 덤프 각 10개, `summary.json`, `verify_*.json`) |
| 변환 가중치 | vAi 저장소의 `data/ckpts/lightwam/libero_10/`(`model.safetensors`, `config.json`). `.gitignore` 대상이다 |
| vAi 빌드 | **12/13 완료.** g++ 14.2(apt), Vulkan SDK 1.4.357.0(`~/vulkansdk`, glslc shaderc 2026.3). `CC=gcc-14 CXX=g++-14 cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release`. `demo-mnist`가 NVIDIA(GPU 1)에서 문서의 기대값대로 나온다 |

**VRAM 예상:** PyTorch FP32 기준 실행 약 9GB, FP32와 BF16 동시 약 13GB, vAi FP16 약 3–4GB. umT5-xxl은 FP32로 22.7GB라 함께 올릴 수 없지만 LIBERO는 캐시를 쓰므로 필요 없다.

**속도 측정 주의:** 노트북 GPU라 발열·전력 제한이 있다. 논문의 RTX 4090 수치와 직접 비교하지 않고, 같은 장비에서 vAi와 PyTorch를 비교한다.

## 주간 계획

휴가 전에 DiT 블록 1개와 액션 헤드를 원본과 맞춰 둔다. 휴가 뒤 첫 주에는 나머지 블록 복제와 연결에 집중한다.

| 기간 | 목표 | 주요 작업 | 완료 기준 및 공유 산출물 |
|---|---|---|---|
| **12/11–12/13** | 기준 실행과 구조 확정 | ~~환경 구성, 가중치·텍스트 캐시 다운로드, 구조 확인~~(12/11 완료). ~~원본을 FP32·BF16으로 실행해 단계별 중간값과 블록별 최대값 저장~~(12/13 완료, 관측 10개). ~~가중치 변환과 변환 검증~~(12/14 주 작업을 앞당겨 완료). 텍스트 캐시 일치 확인. VAE 담당과 허용 오차, latent 규격 합의 | **구조 확정(완료).** 정답 데이터 한 세트 공유. **residual dtype FP16으로 결정(완료)** |
| **12/14–12/20** | 첫 블록, 액션 헤드 | ~~가중치 변환 후 결과 비교~~(완료). 주 초에 VAE 담당과 가짜 그룹(Conv 하나, Linear 하나)으로 이미지부터 액션까지 돌려 입출력 이름과 pytest 흐름을 정한다. RoPE 주파수 지정과 단위 테스트. 컨텍스트 인코더 구현. 정답 latent로 패치 임베딩과 DiT 블록 1개 구현. 저장한 `adapted` 토큰으로 어댑터와 액션 헤드 단독 구현 | **DiT 블록 1개, 액션 헤드가 허용 오차 이내** |
| **12/21–12/27** | **휴가** | **작업 없음** | — |
| **12/28–1/3** | 전체 구조 연결 | 블록 0–24 복제, 어댑터 3개와 액션 헤드 연결. 1/1 휴일 고려 | 정답 latent로 **액션 청크 출력** |
| **1/4–1/10** | 오차 수정과 연동 | 단계별 중간 출력 비교와 수정. 로봇 상태 전처리와 액션 후처리를 Net 밖(`demo.cpp`, Python 래퍼)에 구현. `PolicyNet`과 `VaeNet`을 최종 Net(`net.h`)으로 연결 | **이미지부터 액션까지 전체 실행** |
| **1/11–1/17** | 구현 확정 후 검증 | **1/11–1/13:** 남은 오류 수정, 인터페이스와 가중치 로딩 확정. **1/14–1/17:** 반복 호출 검증. VAE 담당의 FP16 결과로 남은 문제 블록만 FP32로 전환. PyTorch latent와 vAi latent의 액션 차이 비교. 가능하면 LIBERO 시뮬레이션 몇 개 작업으로 closed-loop 확인 | **1/13 구현 완료.** 이후 검증 결과와 결함 목록 공유 |
| **1/18–1/20** | 최종 검증과 인계 | 결함 수정과 재검증. 대표 입력 회귀 검증. PR 정리(`models/experimental/lightwam`, 정답지 스크립트 제외). 체크포인트 공개 범위 결정 | **1/20 최종 검증 완료** |

## 검증 항목

- **연산:** RoPE, q·k RMSNorm, GELU, self-attention, cross-attention, pooler MHA를 원본과 비교한다.
- **중간 출력:** 패치 임베딩, 컨텍스트(`text_embedding` 출력), DiT 첫 블록, 블록 8·16·24 출력과 어댑터 출력, 층별 pooling 출력, 융합 출력, 최종 액션을 본다.
- **오차 지표:** 최대 절대 오차와 RMSE에 더해 상대 오차와 cosine similarity를 본다. Wan activation은 층마다 크기 차이가 커서 절대 오차만으로는 층별 기준을 정하기 어렵다.
- **입력:** 여러 작업 문장과 관측을 쓴다. 정답 latent 입력과 실제 이미지 입력을 둘 다 확인한다.
- **반복 호출:** 같은 입력을 반복했을 때와 입력 순서를 바꿨을 때 결과가 같은지 본다.
- **전체 연동:** PyTorch latent와 vAi latent를 넣었을 때의 최종 액션 차이를 VAE 담당과 같이 본다.
- **정밀도:** 원본 평가는 BF16으로 돌린다. FP32와 BF16 실행 결과의 차이를 허용 오차의 하한으로 삼는다. 최종 액션은 상대 오차 7e-3 이하 통과, 1.7e-2 초과 실패(위 "허용 오차 기준").
- **closed-loop (가능하면):** 수치가 맞아도 FP16 실행의 작업 성공률은 따로 확인해야 한다. LIBERO 시뮬레이션 몇 개 작업으로 본다.

## 협업 일정

- **12/13까지:** 정답 데이터를 한 세트로 정한다(같은 입력, 같은 전처리, 같은 latent에서 나온 덤프). 기준 입력, 정답 latent, latent 규격(dtype, 축 순서, 정규화 포함 여부)을 받는다. 원본 중간값, 블록별 최대값, 허용 오차 기준(VAE latent는 BF16 차이 최대 6.5e-2, 중앙값 4.9e-2), 기준 실행 조건(SDPA math, TF32 끔), 비교 스크립트 요구 사항(최대 절대 오차, RMSE, 상대 오차, cosine similarity)을 넘긴다. 위 "입력 준비와 후처리"의 이미지 전처리 확인 결과를 VAE 담당에게 전달한다.
- **12/16까지 (제안):** VAE 담당이 공용 비교 스크립트를 공유한다.
- **12/20까지:** 두 사람의 가중치 변환이 같은 체크포인트에서 나왔는지 확인한다.
- **1/10까지:** VAE 담당의 이미지 전처리와 vAi 인코더 출력을 연결한다. 전처리가 원본 평가 코드와 같은지(뒤집기, 카메라 순서, Resize 방식) 같이 확인한다.
- **1/13까지:** 기능과 인터페이스를 확정한다.
- **1/14–1/20:** VAE 담당은 FP16 확인과 속도 측정을 맡고, 나는 결함 수정에 집중한다. 전체 연동 검증은 같이 한다.

## 위험 요소

- ~~**FP16 오버플로:**~~ **해소(12/13).** 실제 관측 10개에서 최대값이 FP16 한계의 2.9% 이하이고, FP16 미리보기 오차도 허용 기준 안이다. residual까지 FP16으로 둔다. 1/17의 FP16 확인은 vAi 커널 차이로 생기는 문제를 찾는 용도로만 쓴다.
- **기준 실행 재현성:** 이 GPU에서 PyTorch 기본 SDPA는 틀린 값을 낸다. 정답 데이터를 다시 만들거나 다른 장비에서 비교할 때도 math 백엔드와 TF32 끔을 지킨다. VAE 담당에게도 알린다.
- **휴가 직후 작업 집중:** 액션 헤드와 어댑터를 12/14 주에 저장값으로 먼저 맞춰, 12/28 주에는 블록 복제와 연결만 남긴다.
- ~~**vAi 빌드 환경:**~~ **해소(12/13).** 내 PC는 설치와 빌드 확인을 마쳤다. VAE 담당 PC는 따로 확인한다.
- **텍스트 임베딩 사전 계산의 제약:** LIBERO 밖의 새 문장을 쓰려면 umT5(BF16 11.4GB)를 따로 돌려야 한다. 데모 범위를 정할 때 같이 정한다.
- **체크포인트 공개 범위:** 코드 저장소는 MIT 라이선스다. 체크포인트 저장소에는 라이선스 표기가 없으므로, 변환한 가중치와 결과의 공개 여부는 1/20 전에 정한다. 코드와 변환 도구는 공개할 수 있다.
