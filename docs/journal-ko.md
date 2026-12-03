# 작업 일지 (Work Journal)

무엇을 시도했고, 무엇이 막혔고, 숫자가 얼마였는지 그때그때 남기는 개발/연구 기록소입니다.
**다듬지 않습니다.** 초기 추측, 헛다리, 나중에 뒤집힌 결론도 그대로 보존합니다.
그게 이 기록이 존재하는 이유입니다.

> [!NOTE]
> 작업 일지 항목 누적으로 인한 문서 비대화 및 렌더링 지연을 방지하기 위해 **날짜별 개별 문서(docs/journal/YYYY-MM-DD.md)**로 분할 관리됩니다.
> 본 문서(journal-ko.md)는 전체 마일스톤 현황 및 날짜별 세부 일지를 연결하는 **마스터 대시보드(Master Dashboard)** 역할을 수행하며, **모든 항목은 최신순(내림차순, 2026-09-15 → 2026-09-07)**으로 일관되게 정렬되어 있습니다.

- **작성 규칙**: [journal-rules.md](journal-rules.md) (새 일지 작성 전 필독)
- **검증된 지식/가이드**: [getting-started-ko.md](getting-started-ko.md) (승격 규칙 준수)

---

## 최신 베스트 정책 현황 (Current Best Policy)

- **배포 파일**: [`policies/jump.onnx`](../policies/jump.onnx) (체크포인트: Run 59 `model_3050.pt` Golden + `jump_duration = 0.52s` 핸드오버)
- **최신 주요 성능 지표** (Warp 50 Hz 네이티브 물리 실측):
  - **착지 후 종종거림 (Treading Chatter)**: **16회(탭댄스) $\to$ 0회(지면 완전 흡착 밀착, 완전 박멸!)** ✅
  - **착지 후 액션 변화율 (ActRate)**: **$1.896\,\text{rad/s} \to 0.017\,\text{rad/s}$ (99% 소멸, 초정숙 안착)** ✅
  - **전방 이동량 ($X$)**: **$+86.4\text{ mm}$ (Run 58의 $+224.3\text{ mm}$ 대비 13.8cm 단축, 61% 대폭 억제!)** ✅
  - **횡방향 편차 ($Y$)**: **$-25.7\text{ mm}$ (Run 58의 $-164.0\text{ mm}$ 대비 13.8cm 단축, 84% 박멸!)** ✅
  - **최대 전방 속도 ($V_x$)**: **$+0.26\text{ m/s}$ (Run 58의 $+0.52\text{ m/s}$ 대비 50% 반토막)** ✅
  - **도약 정점 높이 ($Z$)**: **$143.6\text{ mm}$ (기립 키 115.7mm 대비 $+28\text{ mm}$ 강력한 고공 체공 유지)** ✅
  - **착지 후 기립 복귀 높이**: **$115.7\text{ mm}$ (Pitch $1.5^\circ$, Roll $2.7^\circ$ 완벽한 직립 안착)** ✅
  - **물리 롤아웃 종합 판정**: **>> PASSED (착지 탭댄스 0회 박멸 + 전방 돌진 61% 억제 + 제자리 수직 점프 완성)** ✅

![착지 종종거림 비교 정면 뷰](media/landing_chatter_fix_comparison.gif)
![착지 종종거림 비교 측면 뷰](media/landing_chatter_fix_side_comparison.gif)

---

## 마일스톤 요약 (Milestones at a Glance) — 최신순(내림차순) 정렬

| 날짜 | 핵심 주제 | 주요 성과 및 달성 지표 | 상세 일지 |
| :--- | :--- | :--- | :---: |
| **2026-12-03** | **아라베스크 아다지오 90° 피벗 턴 `Run 04` (`model_800.pt`) & 갈라 II 갱신 (`microduck_gala_v2.gif`)** | 발목 롤 부재·발폭 `21.7 mm` 발 바깥 모서리 균형 한계(`t≈0.80 s` 횡전복)를 `period = 6.0 s` 4스텝 아다지오(`0.672 s` 리프트/턴 + `0.318 s` 호흡)로 해결해 `256-env Full-DR` **낙상 `0.4% / 0.0%`** (`end_yaw +101.2°/+99.7°`, `free_z 122.0/120.5 mm`, `stance_cnt 100.0%`, `free_cnt 0.0%`, `stance_slip 3.9 mm/s`, `neckMean +6.5°`) 및 CPU BAM `4/4` 무전복(`reach -72.4 mm`, `lag=1 +89.0°`, `free_taps 0`, `ballet_walk +89.1°`) 달성 → [`policies/arabesque_pivot.onnx`](../policies/arabesque_pivot.onnx) (`policies/passe_pivot.onnx` 보존) 및 갈라 II [`microduck_gala_v2.gif`](media/microduck_gala_v2.gif) (`1911 steps`, `Fell anywhere: False`) 완성 | [2026-12-03](file:///d:/Source/Github/microduck_rl/docs/journal/2026-12-03.md) |
| **2026-12-03** | **오픈 파세(Passé) `Run 03` (`model_700.pt`): 상체 숙임(`9.1°→0.1°`) 제거 및 전방 오픈 자세 승격** | `run02` 하강 스냅 원인을 규명해 `passe_envelope` 하강 완화(`0.44..0.64`)·`rf_out_req` 부호 정합·`roll_tgt -26°`·`fell_over 50°`로 재설계 후 `run03` 완주(`ep_len 199.43/200`). **`model_700.pt` 승격**: CPU BAM `lag=1/0` 모두 `fell=False, L_all=True`, **`pitch +0.1°`**, **`rf_fwd +70.8 mm`**, **`rf_out 66.5 mm`**, `handover` 2종 무전복, `256-env Full-DR` **낙상 `0.0% / 0.8%`** (`stagger 2.8 mm`) → [`policies/passe.onnx`](../policies/passe.onnx) | [2026-12-03](file:///d:/Source/Github/microduck_rl/docs/journal/2026-12-03.md) |
| **2026-12-02** | **우아한 직립 제자리 180° 피벗 턴 `Run 08` (`model_700.pt`): `±30°` 롤 흔들림·착지 꺼짐·yaw 역행 제거 및 전복 0% 달성** | `Run 07`의 `±30°` 좌우 롤·착지 웅크림(`125→96 mm`)·yaw 역행(`-6.3°`) 원인이 하이 리프트(`120 mm`) 정적 CoM 이동임을 규명하고 LIP `~30 mm` 낮은 스텝 8스텝(`period = 5.0 s`, `pivot_trunk_roll = -6.0`, `max_roll = 8°`)으로 재설계. **`model_700.pt` 승격**: `256-env Full-DR` **낙상 `0/256 (0.0%)`** (`end_yaw +186.6°/+186.8°`, `stance_cnt 100.0%`, `maxRoll 9.1°`, `neckMin +5.3°/+5.4°`), CPU BAM 4/4 통과(`lag=1 +219.9°`, `maxRoll 9.4°`, `minZ 100 mm`, `neckMin +4.2°`, `stance_hops 0`, `ballet_walk +218.8°`) → [`policies/passe_pivot.onnx`](../policies/passe_pivot.onnx) | [2026-12-02](file:///d:/Source/Github/microduck_rl/docs/journal/2026-12-02.md) |
| **2026-12-02** | **파세 교대 90° 아다지오 피벗 턴 `Run 06–07`: 꼿꼿한 머리 자세·느린 호흡 복원 및 `model_500.pt` 승격** | `run05` 8스텝의 목 숙임(`-76.7°`)·과잉 회전(`+240°`)과 `run06`(`10 s`, 체공 `1.38 s` 횡진자 한계 초과) 실패를 규명해 `period = 8.0 s` 4스텝 아다지오(체공 `0.832 s` + 양발 호흡 `0.488 s`, `pivot_head_poise = -4.5`)로 재설계. 후반 웅크림 회피 위해 교차 평가 후 `model_500.pt` 승격: `256-env Full-DR` **`3.1% / 4.3%`** 낙상(`end_yaw +102.5°/+101.7°`, `neckMin -1.4° / neckMean +7.5°`), CPU BAM 4/4 통과(`lag=1 +93.0°`, `neckMin -1.3°`, `R5.6 z=112.8 mm`, `ballet_walk +83.9°`) → [`policies/passe_pivot.onnx`](../policies/passe_pivot.onnx) | [2026-12-02](file:///d:/Source/Github/microduck_rl/docs/journal/2026-12-02.md) |
| **2026-12-01** | **아라베스크 교대 180° 피벗 턴 `Mjlab-ArabesquePivot-Flat-MicroDuck` 신설 및 `Run 01` (`model_1100.pt`) 승격** | 8스텝 Pure-Turnout 주기(`period = 11.0 s`, 4×[L `0°→+22.5°`, R `-22.5°→0°`], 내회전 CoM 이탈 제거)로 무홉 교대 아라베스크 턴 완성. `256-env Full-DR` `11.7%`/`14.5%` 낙상(`end_yaw +198.1°/+193.9°`, `free_z 110.6/111.9 mm`, `stance_cnt 96.0%`, `free_cnt 6.2%`, `stance_slip 15.5 mm/s`), CPU BAM `alpha_stand` `10/10`(`+196.3°`)·`ballet_walk` `7/10`·노이즈 `lag=1` `9/10` 통과(단, 무잡음 `lag=1` 스텝 7 1회 낙상) → [`policies/arabesque_pivot.onnx`](../policies/arabesque_pivot.onnx) | [2026-12-01](file:///d:/Source/Github/microduck_rl/docs/journal/2026-12-01.md) |
| **2026-12-01** | **파세 교대 180° 피벗 턴 `Mjlab-PassePivot-Flat-MicroDuck` 신설 및 `Run 05` (`model_999.pt`) 승격** | Run 01–04 스텝 2 전복 원인을 MuJoCo 평지 CoM 역기구학(`hip_roll` 부호 반전 `LF_tilt 39.2°→2.7°` + 내회전 시 CoM 34.1 mm > 발폭 21.7 mm)으로 규명 후 8스텝 Pure-Turnout으로 해결. `256-env Full-DR` `11.3%`/`12.1%` 낙상(`end_yaw +217.1°/+210.8°`, `free_z 99.8/102.5 mm`, `stance_cnt 97.7%/98.3%`, `free_cnt 5.1%/3.4%`, `stance_slip 11.7/10.7 mm/s`), CPU BAM `lag=1`/`lag=0`/`alpha_stand`/`ballet_walk` 4/4 통과 → [`policies/passe_pivot.onnx`](../policies/passe_pivot.onnx) | [2026-12-01](file:///d:/Source/Github/microduck_rl/docs/journal/2026-12-01.md) |
| **2026-12-01** | **파세(Passé / 플라밍고 외발 정지) `Mjlab-Passe-Flat-MicroDuck` 학습 및 승격** | `Run 01 model_600.pt` → `policies/passe.onnx` 승격 (`256-env Full-DR` `ballet_frac=0.0` `1/256`·`1.0` `3/256` 낙상, `1.20 s` 외발 홀드 `rf_z≈124.3 mm` / `r_cnt=0.0%` / `L_drift≤8.5 mm`, CPU BAM `lag=1`/`0` 및 `alpha_stand`/`ballet_walk` 핸드오버 `fell=False`) | [2026-12-01](file:///d:/Source/Github/microduck_rl/docs/journal/2026-12-01.md) |
| **2026-11-27** | **문워크(Moonwalk) `Mjlab-Moonwalk-Flat-MicroDuck` 실험 및 기구 한계 정리** | `Run 04`까지 `0/256` 낙상·`back_dist=245.3 mm` 달성했으나, 프레임 재감사 결과 양발 분리 `11.6 mm`·`63.0%` 양발 동시 팝업의 종종걸음 판정 + 발가락 관절 부재(`55–65 mm` 보폭 상한)로 **기구 한계 폐기** (`policies/moonwalk.onnx` 삭제) | [2026-11-27](file:///d:/Source/Github/microduck_rl/docs/journal/2026-11-27.md) |
| **2026-11-27** | **아라베스크 하이 백킥 `Mjlab-BackKick-Flat-MicroDuck` 신설 및 `Run 02` (`model_599.pt`) 완성** | 왼발 단일지지 아라베스크 하이 킥(`HOLD rf_z=154.2 mm`, `rf_back=80.5 mm`, `l_cnt=100.0%`, `r_cnt=0.0%`) 후 양발 직립 복귀(`REST@2.8s rf_z=2.3 mm`, `stagger=2.5 mm`, `tilt=8.3°`); `Run 01` 복귀 정체(공중 216 mm 정지)를 양측 추적 + 2층 rest 보상 + 공중 패널티로 해결; 256-env DR `0/256` (HOME) / `3/256` (tiptoe) 낙상, CPU BAM `lag=1`/`0` & `alpha_stand`/`ballet` 인계 통과 → [`policies/back_kick.onnx`](file:///d:/Source/Github/microduck_rl/policies/back_kick.onnx) 배포 준비 (실기 미측정) | [2026-11-27](file:///d:/Source/Github/microduck_rl/docs/journal/2026-11-27.md) |
| **2026-11-27** | **부엉이 뒤돌아보기(Curious Peek) `Mjlab-OwlLook-Flat-MicroDuck` 신설 및 `Run 01` (`model_599.pt`) 완성** | • `head_yaw +155°` 전 구간 자가충돌 `ncon=0` 및 후방 CoM 전복(`-13.6 mm`)을 평면 플리에(`z 106 mm`)로 상쇄하는 균형해를 검증해 `Mjlab-OwlLook-Flat-MicroDuck`를 신설하고 `Run 01` 600 iters(`30분 04초`, `Mean reward 107.62`) 완주 후 **`model_599.pt`** → [`policies/owl_look.onnx`](../policies/owl_look.onnx) 승격<br>• **256-env Full-DR**: `HOME_FRAME`·까치발 스폰 모두 전복 **`0/256 (0.0%)`** (`HOLD hyaw +154.2°`, `hroll_rng 26.3°`, `z 106.8 mm`, `maxDrift 2.4 mm`, `REST@2.8s z 115.6 mm`, `hyaw -1.1°`)<br>• **CPU MuJoCo BAM (`condim=4, lag=0/1`)**: `hyaw +154.5(max +155.4)°`, `hroll [-13.3°, +14.4°]`, `bodyYawDrift 0.5°`, `drift 2.5 mm`, `min_sole_flat 0.9962`, `alpha_stand`·`ballet.onnx` 핸드오버 무전복(`final_z 115.9 / 129.2 mm`), GIF [`owl_look_run01.gif`](media/owl_look_run01.gif)·[`ballet_walk_to_owl_look.gif`](media/ballet_walk_to_owl_look.gif) 및 단위 테스트 `10 passed` 검증 | [2026-11-27.md](journal/2026-11-27.md#2026-11-27--부엉이-뒤돌아보기curious-peek-mjlab-owllook-flat-microduck-신설-및-run-01-model_599pt-완성) |
| **2026-11-27** | **리듬 바운스 & 헤드 그루브 댄스 `Mjlab-Dance-Flat-MicroDuck` 신설 및 `Run 01` (`model_500.pt`) 완성** | • 자가충돌 `ncon=0` 한계 검증(`head_pitch<=0.58`, `head_roll<=0.24`)을 바탕으로 4회 무릎 바운스(`94 BPM`) + 2회 4축 머리 그루브 스웨이를 위상 규약(`period 4.0 s`, `φ=0.70` 복귀)으로 구현해 `Run 01` 600 iters(`30분 26초`, `Mean reward 104.51`, `fell_over 0.0000`) 완주 후 **`model_500.pt`** → [`policies/dance.onnx`](../policies/dance.onnx) 승격<br>• **256-env Full-DR**: `HOME_FRAME`·까치발 스폰 모두 전복 **`0/256 (0.0%)`** (`z 92.2..116.3 mm / rng 24.2 mm`, `max|hyaw| 32.8°`, `max|hroll| 14.5°`, `maxDrift 5.0 mm`, `REST@2.8s z 116.1 mm`)<br>• **CPU MuJoCo BAM (`condim=4, lag=0/1`)**: `z=[91.4, 116.8] mm`, `hyaw=[-32.9°, +33.2°]`, `hroll=[-13.9°, +14.5°]`, `drift 5.4 mm`, `min_sole_flat 0.9953`, `alpha_stand`·`ballet.onnx` 핸드오버 무전복(`final_z 115.8 / 129.3 mm`), GIF [`dance_run01.gif`](media/dance_run01.gif)·[`ballet_walk_to_dance.gif`](media/ballet_walk_to_dance.gif) 및 단위 테스트 `10 passed` 검증 | [2026-11-27.md](journal/2026-11-27.md#2026-11-27--리듬-바운스--헤드-그루브-댄스-mjlab-dance-flat-microduck-신설-및-run-01-model_500pt-완성) |
| **2026-11-27** | **발레 인사(레베랑스) `Mjlab-BalletBow-Flat-MicroDuck` 신설 및 `Run 01` (`model_500.pt`) 완성** | • 기구·정역학 평형해(`BOW_Z 95 mm`, `BOW_PITCH +22.9°`, 자가충돌 `0`, `condim=4`)와 런타임 위상 규약(`period 4.0 s`, `φ=0.70` 복귀)으로 `Mjlab-BalletBow-Flat-MicroDuck`를 구축하고 `Run 01` 600 iters(`30분 17초`, `Mean reward 95.45`, `fell_over 0.0000`) 단번에 완주 후 **`model_500.pt`** → [`policies/ballet_bow.onnx`](../policies/ballet_bow.onnx) 승격<br>• **256-env Full-DR**: `HOME_FRAME` 전복 **`0/256 (0.0%)`** (`HOLD pitch +22.2°`, `z 96.9 mm`, `maxDrift 5.1 mm`, `REST@2.8s pitch +0.6°`, `z 115.6 mm`), 까치발 스폰 전복 **`2/256 (0.8%)`**<br>• **CPU MuJoCo BAM (`condim=4, lag=0/1`)**: `HOLD pitch +22.2°`, `z 97.0 mm`, `max|roll| 0.3°`, `drift 6.1 mm`, `min_sole_flat 0.9962`, `REST@2.8s` `stagger 0.1 mm`, `alpha_stand`·`ballet.onnx` 핸드오버 무전복(`final_z 116.3 / 127.6 mm`), GIF [`ballet_bow_run01.gif`](media/ballet_bow_run01.gif)·[`ballet_walk_to_bow.gif`](media/ballet_walk_to_bow.gif) 및 단위 테스트 `10 passed` 검증 | [2026-11-27.md](journal/2026-11-27.md#2026-11-27--발레-인사레베랑스-mjlab-balletbow-flat-microduck-신설-및-run-01-model_500pt-완성) |
| **2026-11-20** | **한발 아라베스크 턴 `Mjlab-BalletTurn-Flat-MicroDuck` 신설 및 `Run 01~02` (`model_799.pt`) 완성** | • 기구·물리 전수 검증(`hip_roll ±22°` 제약, `head_yaw` 요 관성 `31.7%` 스포팅, `condim=4` 비틀림 마찰)을 바탕으로 한발 아라베스크 회전 태스크를 구축하고, `Run 01`(1,000 iters)의 정지 스플릿 런지(`stagger 107 mm`) 결함을 가산+정밀 `stand_rest`와 연속 체공 보너스(`sustain_air_s`)로 해소한 `Run 02` 800 iters 완주 후 **`model_799.pt`** → [`policies/ballet_turn.onnx`](../policies/ballet_turn.onnx) 승격<br>• **256-env Full-DR**: `HOME_FRAME` 전복 **`0/256 (0.0%)`** (`TURN +314.6°`, `RF_z 132.5 mm`, `BRAKE z 112.7 mm`, `stagger 4.5 mm`), 까치발 스폰 전복 **`1/256 (0.4%)`** (`TURN +315.8°`, `RF_z 131.8 mm`, `stagger 4.3 mm`)<br>• **CPU MuJoCo BAM (`condim=4, lag=1`)**: `3.0 s` 턴 **`+370.8°`** (`wz 2.04 rad/s`, `RF_z 143.1 / max 190.7 mm`, `back +73.5 mm`, 연속 한발 체공 `0.86 s`, `Rcon 8.0%`), `BRAKE` 양발 `100%` 접지 정지(`wz 0.02`, `stagger 3.5 mm`), `ballet.onnx` 보행 핸드오버 무전복(`+376.2°`, 까치발 복귀 `z 128.6 mm`), GIF [`ballet_turn_run02_799.gif`](media/ballet_turn_run02_799.gif)·[`ballet_walk_to_turn.gif`](media/ballet_walk_to_turn.gif) 및 단위 테스트 `24 passed` 검증 | [2026-11-20.md](journal/2026-11-20.md#2026-11-20--한발-아라베스크-턴-mjlab-balletturn-flat-microduck-신설-condim4-비틀림-마찰-검증-및-run-0102-model_799pt-완성) |
| **2026-11-19** | **직선 다리·포인 발끝·정렬 착지 발레 그랑 주테 `Run 07~08` (`model_450.pt`) 완성** | • `knee = 0°`가 `57.5°` 조류형 굴곡임을 FK로 규명해 `limit_rad=1.02`로 무릎 잠금을 풀고 `jump_ballet_grand_jete_reward`·`jump_grounded_sole_level`·`jump_post_landing_feet_align` 도입(`Run 07`), 이어 `jump_flight` 무릎 접기 상한 포화(`max_clearance_score=1.0`, `GRAND_JETE_WEIGHT=600`)로 `Run 08` 완주 후 **`model_450.pt`** → [`policies/ballet_jump.onnx`](../policies/ballet_jump.onnx) 승격<br>• **256-env DR**: `HOME_FRAME`·까치발 스폰 모두 전복 **`0/256 (0.0%)`** (`peak 143.7 / 143.0 mm`, `min_fz 51.8 / 49.5 mm`, `split 83.2 / 85.0 mm`, `final_z 114.6 / 114.7 mm`)<br>• **CPU MuJoCo BAM**: `HOME_FRAME` 정점 `147.9 mm`·**무릎 굽힘 `(28.7°, 34.7°)`**·**정강이-발끝 정렬 `(15.1°, 10.8°)`**·**양발 포인 `(-22.5°, -77.4°)`**·착지 정렬 **`stagger 0.2 mm`** (`fp -0.1°/-0.5°`, `rebound 0`), `SettledStand` 무재도약(`rebound 0`), `ballet.onnx` 보행 위상 스윕 `0/11` 전복(`split 60.9..136.5 mm`), GIF [`ballet_jump_run08_450.gif`](media/ballet_jump_run08_450.gif)·[`ballet_walk_to_jump.gif`](media/ballet_walk_to_jump.gif) 검증 완료 | [2026-11-19.md](journal/2026-11-19.md#2026-11-19--직선-다리포인-발끝정렬-착지-발레-그랑-주테-run-0708-model_450pt-완성) |
| **2026-11-19** | **발레 점프 5단계 CMJ 그랑 주테 `Run 06` (`model_300.pt`) 완주·승격 및 `ballet.onnx` 직접 핸드오버 완성** | • `HOME_FRAME` + `50%` `ballet_tiptoe_spawn` 기반 5단계 CMJ(`1.0 s`) `Run 06`(`run06_cmj_grand_jete` → `resume`, 400 iters) 완주 후 `250`/`300`/`350`/`399` 교차 검증으로 **`model_300.pt`** → [`policies/ballet_jump.onnx`](../policies/ballet_jump.onnx) 선정(`350`의 `zero_head_obs` 2차 재도약·`399`의 종료 재웅크림 배제)<br>• **256-env DR**: `HOME_FRAME` 전복 `0/256 (0.0%)`·스플릿 `135.8 mm`, 까치발 스폰 전복 `1/256 (0.4%)`·스플릿 `131.1 mm`·기립 `115.8 mm`<br>• **CPU MuJoCo BAM**: `ballet.onnx` 보행 위상 스윕 `trig=70..90` 전복 **`0/11`**(`trig=75`: 웅크림 `83.5 mm`, 정점 `145.2 mm`, `Vz +0.638 m/s`, 체공 `11`스텝, **스플릿 `136.8 mm`**, 까치발 복귀 `128.8 mm`), `HOME_FRAME` 단독(`146.8 mm`, 스플릿 `107.3 mm`, 재바운드 `0`), `infer_policy.py` `ballet_jump` `1.0 s` 자동 기본값 적용 및 [`ballet_jump_run06_300.gif`](media/ballet_jump_run06_300.gif)·[`ballet_walk_to_jump.gif`](media/ballet_walk_to_jump.gif) 생성 | [2026-11-19.md](journal/2026-11-19.md) |
| **2026-11-18** | **발레 점프(그랑 주테) `Mjlab-BalletJump-Flat-MicroDuck` 신설 및 Run 04 (`model_850.pt`) 공중 68.7 mm 스플릿·무전복 기립 달성** | • `jump_scissor_split_reward`의 월드 절대 `yaw` 버그(`yaw_gate=0`)·`ankle_gate` 과감쇠(`0.11`)·체공 윈도우 불일치를 규명·수정하고 `Mjlab-BalletJump-Flat-MicroDuck` (`symmetry_cfg=None`, 비경합 스플릿 윈도우) 신설<br>• `Run 04` (`run04_grand_jete`, 1,000 iters) 완주 후 **`model_850.pt`** → [`policies/ballet_jump.onnx`](../policies/ballet_jump.onnx) 선정 (`256-env DR`: 전복 `2/256 (0.8%)`, 정점 `147.7 mm`, 발 뜸 `41.3 mm`)<br>• **CPU MuJoCo BAM**: 정점 `137.5 mm` (`ΔZ +64.0 mm`), `Vz +0.604 m/s`, **Step 11 그랑 주테 스플릿 `68.7 mm`** (`L +35.5 / R -33.2 mm`), 재바운드 홉 `0회`, 기립 `117.1 mm` (`Pitch 5.96°`, `Roll 2.56°`), 데모 GIF [`ballet_jump_run04_850.gif`](media/ballet_jump_run04_850.gif) 생성 (잔존 편차: 착지 왼발 `+37.5 mm`, `Yaw -21.2°`) | [2026-11-18.md](journal/2026-11-18.md) |
| **2026-11-17** | **발레 까치발 걸음 Run 10~12: 4-DOF 머리 고정(`<=0.5°`)·대칭 교차 보행(`2.8 Hz`) 완성 및 탐색 노이즈(`std 0.58→0.20`) 규명** | • 본체 좌표계 평가기(Body-frame `L-R_x_b`)로 `Run 10`(평발 `Align=-0.01` 부동 우회로) 규명 후 `Run 08 model_200.pt` 기반 4-DOF 머리 자세·속도 억제(`ballet_head_poise`)·이륙 램프·교차 게이트 적용 `Run 11` 수행<br>• `Run 11` 후반 전복 원인이 상속 탐색 분산(`std_param 0.44~0.67`)과 `-0.30 action_rate` 충돌임을 규명해 `std_param <= 0.20` 클램프 + 모멘텀 초기화 후 **`Run 12` 150 iters 완주**(`model_100.pt`: `Mean reward 234.80`, `ep_len 933.82`, `nan_state: 0`)<br>• **`run12_model_100.onnx`** CPU BAM(`lag=1`): `lag=0/1` 전복 0건, `Walk(0.08/0.12)` 시 발목 `65°`, `Align 0.71`, 무릎 스탠스/유각 `0.7°/8.5°`, `14~16 sw`(`2.8~3.2 Hz`), `L-R_x_b [-13.1, +18.8] mm` 대칭 교차, **머리 4축 진동 `<= 0.5°`** 달성 및 `docs/media/ballet_tiptoe_walk.gif` 갱신 | [2026-11-17.md](journal/2026-11-17.md#2026-11-17--run-1012-발레-까치발-4-dof-머리-고정본체-좌표계-대칭-교차-보행-완성-및-과잉-탐색-노이즈std-058020-규명) |
| **2026-11-16** | **발레 까치발 걸음 Run 07~09 (종종걸음 감속 및 지연 내성 확보): 스탠스 무릎 게이트·유각기 들림 보상·속도 진행 게이트 적용** | • 스탠스 전용 직선 무릎 게이트(`_ballet_stance_knee_sq`), `foot_clearance`/`foot_swing_height` `target_height` 교정(`0.020→0.033 m`), `ballet_short_step`/`no_stepping` 및 속도 게이트 `ballet_graceful_stride` 적용<br>• `Run 07`(정체)·`Run 08`(`1.7 Hz` 파세 보폭 학습 및 제자리 행진 해킹 규명)을 거쳐 `run08/model_50.pt`에서 `Run 09`(500 iters) 완주 (`model_499.pt` ONNX 내보내기 및 GIF 갱신 완료)<br>• CPU BAM(`lag=1`): `Fwd(0.14)` 접지 전환 `30→18회/2.5s`(약 40% 감속, `vx +0.079 m/s`, `maxLk 10.6°`, `maxLz 29.9 mm`), `Stand` 접지 전환 `31→12회`, `lag=0` 전복 해소(`0/8` 전복) | [2026-11-16.md](journal/2026-11-16.md#2026-11-16--run-0709-발레-종종걸음-해소-스탠스-무릎-게이트유각기-들림-보상속도-진행-게이트로-보행-리듬-감속-및-지연-내성lag06-확보) |
| **2026-11-16** | **발레 까치발 걸음 Run 06 (+1,000 iters 이어학습): 무릎 폄 게이트·머리 자세 제약으로 대칭 En Pointe 보행 완성** | • `ballet_ankle_tiptoe`/`tall_trunk`/`hip_centering` 직선 무릎 게이트 + `ballet_head_poise`(-5.0) + `ballet_flat_foot`(-5.0) 적용해 `1199→2198` 완주(51.5분, `mean_reward 333.71`, `nan_state: 0`)<br>• `mjlab` 16-env `0/16` 전복, CPU BAM(`lag=1`, 20 ms) 실측: `Stand` 정지(`vx +0.004 m/s`), 발목 `67°`, 무릎 `0.2°~1.3°`, 키 `128.9 mm`, 머리 숙임 `+0.4°`, 전진/후진/좌우/양방향 회전(`+0.457`/`-0.502 rad/s`) 대칭 교대 보행 달성<br>• `lag=0`/`lag>=3` 시 초기 기립 전복 확인 (`infer_policy.py --delay 1` 필요). 데모 GIF 갱신 완료 (`docs/media/ballet_tiptoe_walk.gif`) | [2026-11-16.md](journal/2026-11-16.md#2026-11-16--run-06-1000-iters-이어학습-무릎-폄-게이트머리-자세-제약으로-정통-대칭-en-pointe-보행-완성) |
| **2026-11-16** | **발레 까치발 걸음 Run 05 (1,200 iters): 대칭 교대 보행 복원 및 무릎 굽힘 평발·목 숙임 우회로 규명** | • `ballet_hip_centering`(19.4°), `ballet_hip_stagger`(-4.0), `SYMMETRY_CFG`로 좌우 대칭 교대 보행 복원(`Mean symmetry loss 0.0065`)<br>• 직선 무릎 게이트 미적용으로 정지/회전 시 `Knee 43°` 평발 웅크림(`Z=95.6 mm`, `TiptoeAlign=0.00`) 및 `neck_pitch -34.6°` 우회로 규명 | [2026-11-16.md](journal/2026-11-16.md#2026-11-16--run-05-대칭-까치발-보행-재학습1200-iters-좌우-교대-보행-복원-및-무릎-굽힘-평발목-숙임-우회로-규명) |
| **2026-11-16** | **발레 까치발 걸음 Run 04 (+1,500 iters 이어학습): Yaw 편향·우회전 결함 해소 및 커리큘럼 완주** | • `track_yaw_fine`(+2.0, std 0.35), `foot_slip`(-0.3→-0.15), `turn_in_place_min_frac=0.2` 적용 후 Run 03 `model_999.pt`에서 `999→2498` 완주(74.9분, `nan_state: 0`)<br>• CPU BAM 실측: 발목 `68.2°`, 무릎 `0.7°`, 키 `129.1 mm`, `TurnL`/`TurnR(±0.6)` `+0.526`/`-0.704 rad/s` 양방향 회전 복원, `error_vel_yaw` 46.6% 감소, `Stand` 전진 드리프트(`+0.053 m/s`) 잔존<br>• 데모 GIF 갱신 완료 (`docs/media/ballet_tiptoe_walk.gif`) | [2026-11-16.md](journal/2026-11-16.md#2026-11-16--발레-까치발-걸음-run-04-1500-iters-이어학습-yaw-편향우회전-결함-해소-및-커리큘럼-완주) |
| **2026-11-16** | **발레 까치발 걸음 Run 03 사후 물리 계측 및 잔여 커리큘럼·Yaw 편향 진단** | • Run 03(`model_999.pt`, 48.9분) CPU BAM 실측: 발목 `67.3°`, 무릎 `-0.2°`, 키 `129.1 mm`로 평발 국소 최적해 완전 돌파<br>• 잔여 커리큘럼 절반 미진행 및 좌회전 yaw 편향(`Stand +0.177 rad/s`, `TurnR -0.078 rad/s`) 규명 | [2026-11-16.md](journal/2026-11-16.md#2026-11-16--발레-까치발-걸음-run-03-사후-물리-계측-및-잔여-커리큘럼yaw-편향-진단) |
| **2026-11-04** | **발레 까치발 걸음(Run 02) 1,000 iters: 전진 보행(+224mm) 및 무릎 직립(0.4°) 완주, 평발 국소 최적해 규명** | • 목표 각도 68° 및 보행 압력 3.5 강화로 전진 보행( = +224.2\text{ mm}$) 및 곧게 핀 무릎(.4^\circ$, 키 \text{ mm}$) 달성<br>• 합산 보상 구조상 점접촉 전복 리스크 회피로 인한 평발 국소 최적해(.1^\circ$) 규명 및 Run 03 개선안 도출 | [2026-11-04.md](journal/2026-11-04.md) |
| **2026-11-04** | **발레 까치발 걸음(Run 01) 1,000 iters 완주: 까치발 98%, 직립 98%, 넘어짐 0** | • 4,096-env 웜스타트 1,000 iterations 완주 (48분, 98M steps)<br>• 발목 38° 까치발 2.94/3.0 (98%), 키 118 mm 1.98/2.0 (99%), 무릎 곧게 폄 1.46/1.5 (98%)<br>• 전 구간 `fell_over: 0`, `nan_state: 0`, ONNX 및 50단위 체크포인트 저장 완료 | [2026-11-03.md](journal/2026-11-03.md) |
| **2026-10-07** | **Run 109~112: 진짜 체공 발견, 착지 복원, 조건부 골든 선정** | • Run 108 보상 질량 불균형과 체공 발 움직임 과금 버그를 고쳐 `model_33950`에서 실제 양발 체공 확보<br>• 1,024-env: 정점 146.1 mm, 낮은 발 27.6 mm, 전진 +13.5 mm, yaw +1.2°, 최종 Z 117.9 mm, 전복 1.7%<br>• CPU BAM: 정점 133.7 mm, 발 17.4 mm, 최종 Z 118.8 mm, 리바운드 0. yaw/sagittal 과강화는 다른 축 편법으로 실패해 Run 110 설정 보존 | [2026-10-07.md](journal/2026-10-07.md) |
| **2026-10-06** | **Run 108 완주: 전진 −2.8 mm, yaw +3.3°, 넘어짐 0** | • 학습 env 최종 Z 114.5 mm, yaw p90 +11.3°<br>• CPU 롤아웃: 발 9 mm, yaw +12°, 오른발 −27 mm 뒤 착지 | [2026-10-02.md](journal/2026-10-02.md) |
| **2026-10-06** | **Run 108 중간: 착지 후 딛기 사라짐, yaw 중앙값 +2°** | • 학습 env 전진 −2.7 mm, 넘어짐 0/192, 최종 Z 115.3 mm<br>• CPU 롤아웃 yaw +17°, 정점 127 mm(학습 env 141 mm). 발 뒤로 쓸기 −18 mm 남음 | [2026-10-02.md](journal/2026-10-02.md) |
| **2026-10-06** | **Run 107 전진 해결, Run 108: 착지 후 발 고정·yaw 강화** | • 학습 env 전진 중앙값 +21.7 → −2.2 mm, 넘어짐 0/192, 최대 Z 142.7 mm 유지<br>• yaw +6°(p90 +16°), CPU 롤아웃에서 착지 후 한 발 딛기로 +35° 회전. 발 속도 비용을 전 구간으로, yaw −20 | [2026-10-02.md](journal/2026-10-02.md) |
| **2026-10-06** | **Run 107: 이륙·체공 중 발 수평 속도 비용** | • Run 106은 전진 +21.7 mm, offset −3.5에서 정체<br>• 작은 홉 → 공중에서 발 뒤로 쓸기 → 발끝 재착지 → 앞으로 튐. 발 수평 속도에 −50 | [2026-10-02.md](journal/2026-10-02.md) |
| **2026-10-06** | **CPU 평가 넘어짐의 원인은 머리 관측 0 처리** | • 학습 env 평가 스크립트 추가: Run 105·106 모두 넘어짐 0/192<br>• 머리 관측을 실제 값으로 넣으면 Run 106은 발 +11/+12 mm 대칭 착지, 몸통 +10.6 mm, pitch 3.4° | [2026-10-02.md](journal/2026-10-02.md) |
| **2026-10-06** | **Run 106: 전진·옆 이동 페널티를 스폰 기준으로 바로잡음, yaw 페널티 추가** | • 스폰이 ±0.5 m·임의 방향인데 drift 항이 월드 원점 기준이라 전진은 벌받지 않았음(기존 −6은 노이즈)<br>• 체공 중 yaw −12° 회전 발견. 스모크 sagittal −6 → −0.3 | [2026-10-02.md](journal/2026-10-02.md) |
| **2026-10-06** | **Run 104 중간 실측 후 Run 105: 발 이동 비용 3배** | • 체공 0.12 s, 발 20–25 mm, 정점 143.6 mm로 점프는 높아짐<br>• 몸통 +22~+32 mm 전진, 발 +28/+15 mm 앞 착지. offset −30 → −90 | [2026-10-02.md](journal/2026-10-02.md) |
| **2026-10-06** | **Run 104: 체공 판정을 접촉력에서 발 높이로** | • Run 103 중간: 발 0 mm에서 접촉력 < 1 N으로 바닥을 쓸며 체공 보상 수령. 진짜 체공 0.08 s, 발 11.8 mm<br>• takeoff·peak에 발 4 mm 게이트, clearance 기준 0, 발 이동 비용을 step 1부터 | [2026-10-02.md](journal/2026-10-02.md) |
| **2026-10-06** | **Run 103: 몸통 상승 보상 2배, 착지 발 이동 페널티** | • 점프 항 2.9 대 기립 18.5의 불균형이 원인. takeoff 30 → 60, 착지 발 이동 −30 추가<br>• iter 26582 takeoff 4.37, offset −1.19, `fell_over` 0.21 | [2026-10-02.md](journal/2026-10-02.md) |
| **2026-10-06** | **점프 판정 재확인: 체공 0.12 s, 발 15 mm, 발을 앞으로 휘두름** | • 양발 비접촉은 step 8–13뿐. 발이 −18 mm 뒤로 끌린 뒤 공중에서 앞으로 +13/+19 mm<br>• 눈에는 앞발 내밀기로 보임. 정점 높이 대부분은 스쿼트에서 펴는 높이 | [2026-10-02.md](journal/2026-10-02.md) |
| **2026-10-06** | **Run 101 완주 후 Run 102: 기립 가우시안을 좁힘** | • 최종 Z 111.2 mm, 무릎 +14°/−15°, 고관절 −19°/+17°. rise 18.5에서 정체<br>• 111 mm 점수가 0.92라 기울기가 없음. `model_26575`에서 std를 좁혀 재개. iter 26580 `fell_over` 0.04, rise 15.96 | [2026-10-02.md](journal/2026-10-02.md) |
| **2026-10-06** | **Run 101 재개: 높이는 114 mm에서 정체** | • 10-02 04:29 이후 절전, 10-06 07:13에 iter 26578/27894로 재개<br>• 실측: 최종 Z 113.4 mm, 유지 약 114.5 mm, 무릎 약 +3°/−4°, 고관절 −24°/+20°, 홉 0 | [2026-10-02.md](journal/2026-10-02.md) |
| **2026-10-02** | **Run 100 완주: 스쿼트 점프 113 mm, 오른 고관절 +23°** | • `fell_over` 0.2, 에피소드 75스텝, rise 9.4→18.5<br>• 실측: 최종 Z 113.1 mm, 무릎 +10°/−10°, 고관절 −25°/+23°, 홉 0. Run 101은 같은 보상으로 남은 높이 | [2026-10-02.md](journal/2026-10-02.md) |
| **2026-10-02** | **Run 99 완주 후 Run 100: 웅크림–기립을 리셋에 섞음** | • 최종 Z 95.5 mm, 무릎 +45°/−37°, 고관절 −33°/−12°. `fell_over` 0.75, rise 9.5<br>• 리셋 25%는 그 웅크림에서 기립까지. iter 22902 `fell_over` 5.4, rise 9.44, ETA 약 2시간 20분 | [2026-10-02.md](journal/2026-10-02.md) |
| **2026-10-02** | **Run 98 완주 후 Run 99: 고관절 점수를 자세 위에 더함** | • 최종 Z 96.9 mm, 무릎 +40°/−36°, 고관절 −38°/−12°. `fell_over` 5 유지, rise 6.6 정체<br>• 슬루에 따라 고관절 점수를 더함. iter 20400 `fell_over` 3.6, rise 9.10, ETA 약 2시간 22분 | [2026-10-02.md](journal/2026-10-02.md) |
| **2026-10-02** | **Run 98이 iter 18225에서 끊겨 같은 보상으로 재개** | • 프로세스만 사라짐. 트레이스백 없음. `fell_over` 5.0→3.7, rise 6.27→6.59, 에피소드 74스텝<br>• `model_18225`에서 남은 2172 iter. iter 18646: `fell_over` 5.1, 에피소드 72.5스텝, rise 6.69 | [2026-10-02.md](journal/2026-10-02.md) |
| **2026-10-02** | **Run 97 중단, Run 98은 고관절을 평균에 넣어 model_17897에서 재개** | • Run 97 iter 19223: `fell_over` 5→43, 에피소드 73→60스텝. 고관절 곱이 착지 점수를 절반으로 깎음<br>• 슬루 후 고관절은 평균의 한 항. 웅크림 점수 0.56→0.53. iter 17899 `fell_over` 5.2, rise 6.36, ETA 약 2시간 28분 | [2026-10-02.md](journal/2026-10-02.md) |
| **2026-10-02** | **Run 97 착수: 기립 구간에 고관절 부호를 곱함** | • 슬루 종료 후 자세 평균 × 고관절 가우시안(`std` 0.50, 목표 −26°/+26°). Run 96의 오른 −10° 점수는 0.44<br>• `model_17897`에서 +2500 iter. iter 17899, `nan_state` 0, `fell_over` 4.0, ETA 약 2시간 17분 | [2026-10-02.md](journal/2026-10-02.md) |
| **2026-10-02** | **Run 96 완주: 착지 유지, 오른 고관절이 반대로 접힌 채 99 mm** | • `fell_over` 11→5, 에피소드 73스텝, rise 6.4에서 정체<br>• 실측: 정점 132.8 mm, 최종 Z 98.1 mm, roll −0.34°. 무릎 +36°/−30°. step 50 고관절 −34°/−10°(기립은 −26°/+26°) | [2026-10-02.md](journal/2026-10-02.md) |
| **2026-10-01** | **Run 96 착수: 착지 웅크림을 기립 무릎 기울기 위로** | • `std_stand_knee` 0.30→0.60. Run 95의 +35°/−30° 점수 0.03→0.40<br>• `model_15398`에서 +2500 iter. iter 15399: 3.11 s/iter, `nan_state` 0, `fell_over` 10.6, ETA 약 2시간 42분 | [2026-10-01.md](journal/2026-10-01.md) |
| **2026-10-01** | **Run 95 완주: 착지는 섰고, 기립은 무릎 30°에서 정지** | • `fell_over` 180→10.6, 에피소드 길이 22.6→70.4스텝, `time_out` 48. rise는 5.6에서 정체<br>• 실측: 정점 131.5 mm, Vz +0.553 m/s, 최종 roll 0.46°, pitch 0.92°, 홉 0. 최종 Z 102 mm, 무릎 +35°/−30° | [2026-10-01.md](journal/2026-10-01.md) |
| **2026-10-01** | **Run 95 착수: model_12899에서 양발 하중 쿠션, +2500 iter** | • `logs/rsl_rl/jump/2026-10-01_13-42-15_run95_early_rise_hold_knee`, 목표 iter 15399<br>• iter 12906: 3.0 s/iter, `nan_state` 0, `action_rate` −0.05, 쿠션 0.122, `fell_over` 149, ETA 약 2시간 13분 | [2026-10-01.md](journal/2026-10-01.md) |
| **2026-10-01** | **Run 94 전복 원인은 한발 지지. 쿠션은 양발 하중일 때만** | • `model_12899`: step 14 양발 접지 후 step 15부터 오른발 0 N, step 21에 44 mm. roll은 step 21까지 약 0°, step 24에 +13.4° / +336 °/s. 무릎 덤프는 그 뒤<br>• 쿠션 게이트를 `foot_load_balance`로 교체. `jump_foot_gap` 가중치 100은 Δ(−발 높이 차), 체공 기록이 있을 때만 Φ 저장(엇갈린 착지 환급 차단)<br>• 테스트 13개 통과. 64-env 스모크에서 쿠션 1.06→0.11, `nan_state` 0. 4,096-env Run 95는 아직 미착수 | [2026-10-01.md](journal/2026-10-01.md) |
| **2026-10-01** | **Run 94 완주: 착지 무릎은 대칭, step 27에서 여전히 전복** | • iter 12899 종료. `fell_over` 148→141, 에피소드 길이 29.4스텝, `jump_landing_rise` 0.141, `time_out` 0<br>• 실측: 정점 134.4 mm, 비행 중 발 클리어런스 17.4 mm. step 24까지 무릎 +26°/−25°로 짝다리 소멸, step 27에 왼무릎이 풀리며 roll +28° 전복 | [2026-10-01.md](journal/2026-10-01.md) |
| **2026-10-01** | **Run 93 짝다리 착지 실측 후 쿠션 무릎 대칭 점수, Run 94 착수** | • Run 93 `model_10400` 50Hz BAM: 정점 134.7 mm (ΔZ +61.1 mm), Vz +0.589 m/s, 비행 중 발 클리어런스 15.4 mm. step 24에 roll −22.5°로 전복(최종 roll −85°). 보고된 67 mm 클리어런스는 전복 후 들린 발<br>• 쿠션 보상이 `abs(무릎)`라 짝다리에 만점. 부호 있는 곱세 × 대칭 가우시안(`std=0.55`)으로 교체. action_rate 커리큘럼은 resume 카운터(249744) 이후로 연기<br>• 테스트 10개 통과, 64-env 스모크 후 `model_10400`에서 Run 94 4,096-env +2500 iter 착수 (iter 10491 시점 3.1 s/iter, `action_rate` −0.05, `nan_state` 0, `fell_over` 153) | [2026-10-01.md](journal/2026-10-01.md) |
| **2026-09-30** | **Run 92 물리 실측 분석(발 클리어런스 47.3mm 대성공, 무릎 대칭 부호 버그 규명) 및 Run 93 4096-env 대칭 점프 학습 착수** | • Run 92 50Hz BAM 물리 실측 완료: 최대 발 클리어런스 **47.3mm (Run 91 대비 14.3배 폭증, 목표 35mm 초과 달성)**, 상체 도약 $\Delta Z = +67.6\,\text{mm}$ 공중 무릎 Tuck 메커니즘 대성공 검증<br>• 착지 측면 롤 전복(Roll 96°) 원인 정밀 규명: `mdp.py` `jump_landing_rise_reward`에서 무릎 좌우 대칭 부호 누락(좌우 모두 음수 강제)으로 왼쪽 무릎 과신전 짝다리 유발 버그 특정<br>• `knee_err` 대칭 반전(`joint_pos[:, 12] - (-target)`) 및 `cushion_init_knee=0.40` 정규화 코드 수정, 단위 테스트 7/7 및 신설 대칭성 회귀 테스트 통과<br>• 64-env 5-iter 스모크 테스트 무전복/무NaN 완주 후 안정 체크포인트 `model_8700.pt` 기반 Run 93 4,096-env GPU 풀 학습 가동 (`task-152`) | [2026-09-30.md](journal/2026-09-30.md) |
| **2026-09-29** | **Run 92: 공중 발 클리어런스(Foot Clearance 35mm), 무릎 Tuck 해제 및 평면 기립 안착 환경 구축·스모크 통과** | • Run 91 물리 실측에서 규명된 발 뜸 한계(3.3mm) 및 착지 후 발 종종거림(Foot Shuffling) 2대 결함 해결 환경 구축<br>• `squat_to_jump_pose`를 도약 구간(Step $\le 14$, $t \le 0.28\,\text{s}$)으로 한정하여 공중 무릎 Tuck 및 착지 평면 발목 복귀 허용<br>• `jump_foot_clearance_reward`(weight 15.0, Target 35mm) 신설로 양발 체공 시 공중 발 끌어올림 유도<br>• `jump_landing_rise_reward`에 $HOME\_FRAME$ 발목 각도($\pm 0.453\,\text{rad}$) 슬루 정렬 및 양발 대칭 접지 항을 결합하여 짝다리/종종거림 원천 차단<br>• 단위 테스트 7/7 및 Run 91 `model_8450.pt` 웜스타트 스모크 테스트 무결점(`fell_over: 0.0000`, `jump_foot_clearance: +0.1138`, `action_rate: -0.05`) 통과 | [2026-09-29.md](journal/2026-09-29.md) |
| **2026-09-21** | **Run 91 8,450 iters 완주 및 50Hz BAM 물리 실측: 양발 완전 체공 복원, Vz=+0.568m/s 신기록 달성 및 발 뜸(3.3mm)·발 종종거림 한계 규명** | • 4,096-env Run 91 8,450 iters 완주 (`model_8450.pt` 공식 ONNX 내보내기 및 50Hz BAM 물리 실측 완료)<br>• **양발 동시 체공 복원**: `both_airborne` 센서 및 `anti_tiptoe`(-6.0)로 오른발 15N 지렛대 치팅 완전 박멸, Step 6~7/10에서 양발 접촉력 0.00N 달성<br>• **수직 추진력 극대화**: $V_{z,\text{max}} = +0.568\,\text{m/s}$ (역대 최고 가속 경신), 정점 $125.5\,\text{mm}$ ($\Delta Z = +52.0\,\text{mm}$)<br>• **착지 완충 및 호핑 0회 유지**: 완충 딥 $14.2\,\text{mm}$, 기립 $112.6\,\text{mm}$ 무전복 안착(생존율 100%), 리바운드 호핑 0회 박멸 유지<br>• **2대 한계 규명**: `squat_to_jump_pose` 무제한 켜짐으로 공중 Tuck 차단되어 발바닥 클리어런스가 $+3.3\,\text{mm}$에 그치고, 발목 타깃 충돌($11.5^\circ$ vs $25.9^\circ$)로 착지 후 발 종종거림(Foot Shuffling) 발생 | [2026-09-21.md](journal/2026-09-21.md#2026-09-21--run-91-까치발-치팅-원천-차단bilateral-airborne-센서-복원-및-anti-tiptoe-페널티-고공-도약z155mm-4096-env-학습-착수) |
| **2026-09-21** | **Run 90 50Hz BAM 물리 실측 완료: 지면 박차는 속도 극대화(Vz=+0.512m/s), 착지 충격 완충(Cushion 28.0mm), 기립 안착 및 리바운드 호핑 완전 박멸(0회) 달성** | • Run 90 4,096-env 5,655 iters 수렴 완료 (`model_5650.pt` ONNX 익스포트 및 50Hz BAM 물리 실측)<br>• **지면 박차는 속도 극대화**: $V_{z,\text{max}} = +0.512\,\text{m/s}$, 정점 도약고 $137.9\,\text{mm}$ ($\Delta Z = +64.4\,\text{mm}$), 양발 지면 분리 클리어런스 $+16.3\,\text{mm}$ 달성<br>• **착지 무릎 충격 완충 (Landing Cushion)**: 착지 순간 무릎 굴곡 및 고도 딥($28.0\,\text{mm}$, 최저 $109.9\,\text{mm}$)으로 충격 부드럽게 흡수<br>• **스쿼트 복귀 기립 안착 (Rise & Stand)**: 완충 후 부드럽게 기립($111.0\,\text{mm}$)으로 복귀하여 $t \ge 0.36\,\text{s}$부터 정숙 정지<br>• **리바운드 호핑 완전 박멸**: 착지 후 다중 홉 **0회 (0회 완전 박멸)**, 전복률 $0.00\%$, Roll $1.19^\circ$, Pitch $2.25^\circ$ 무결점 수직 밸런스 달성 | [2026-09-21.md](journal/2026-09-21.md) |
| **2026-09-18** | **Run 90 슬루 궤적(Slewed Landing-to-Stand) 보상 개편으로 30스텝 절벽 극복 및 완벽한 기립 안착 4,096-env 학습 착수** | • Run 89 모니터링 중 발견된 30스텝 하드 컷오프 절벽 및 보상 그래디언트 소멸(쿠션 후 전복 자살 국소해) 정밀 규명 및 `task-2500` 안전 중단<br>• 스쿼트에서 일어나듯 부드럽게 일어서는 슬루 궤적(Step 25~50 동안 $Z: 0.100 \to 0.118\,\text{m}$, 무릎 $-0.40 \to 0.0\,\text{rad}$) 및 완충 테이퍼(Step 28~38) 오버랩 설계<br>• 복합 자세 점수($0.5 \times (Z + \text{Knee})$) 및 $\sigma=0.30$ 확장으로 그래디언트 붕괴 원천 차단<br>• 단위 테스트 7/7 통과 및 64-env 스모크 테스트 무결점(`fell_over: 0.0000`, `jump_landing_rise: 1.5982`, 75스텝 완주) 검증 후 4,096-env GPU 풀 학습 가동 (`task-2613`) | [2026-09-18.md](journal/2026-09-18.md#2026-09-18--run-90-슬루-궤적slewed-landing-to-stand-보상-개편으로-30스텝-절벽-극복-및-완벽한-기립-안착-4096-env-학습-착수) |
| **2026-09-18** | **Run 89 고출력 도약 추진 강화, 착지 무릎 충격 완충(Cushion) 및 기립 안착 환경 설계·4,096-env GPU 풀 학습 착수** | • 도약 추진 가중치 강화($15.0 \to 25.0$)로 지면 박차는 수직 가속 극대화<br>• 착지 순간($0.32\sim 0.60\,\text{s}$) 무릎 굴곡($q_{\text{knee}} \ge 0.35\,\text{rad}$) 및 고도 완충($Z \approx 102\,\text{mm}$) 유도 충격 완충 보상(`jump_landing_cushion`, +10.0) 신설<br>• 완충 후 스쿼트에서 일어나듯 정상 기립($Z=118.5\,\text{mm}$, `HOME_FRAME`)으로 복귀하여 정지하는 기립 안착 보상(`jump_landing_rise`, +12.0) 신설<br>• 2차 리바운드 호핑 원천 차단 페널티(`jump_rebound_hop`, -15.0) 신설 및 64-env 스모크 테스트 정상 작동 확인 후 4,096-env GPU 풀 학습 가동 | [2026-09-18.md](journal/2026-09-18.md#2026-09-18--run-89-고출력-도약-추진-강화-착지-무릎-충격-완충cushion-및-기립-안착-설계4096-env-gpu-풀-학습-착수) |
| **2026-09-18** | **Run 88 2,500 iters 완주 및 50Hz BAM 계측: 스쿼트(73.5mm) 기반 양발 순수 지면 이탈(+18.4mm), 도약고 140.6mm(ΔZ=+67.1mm) 및 직립 밸런스(Roll 2.8°, Pitch 5.4°) 완성** | • Run 87 검증 정책 웜스타트 기반 4,096-env 2,500 iters 추가 학습(총 3,998 iters, 2억 4,576만 스텝, 2시간 41분) 완주 및 공식 ONNX 익스포트 완료<br>• 50Hz MuJoCo BAM 물리 실측: 스쿼트($73.5\,\text{mm}$)에서 폭발적 추진($V_{z,\text{max}}=+0.502\,\text{m/s}$)으로 **정점 도약고 $140.6\,\text{mm}$ ($\Delta Z = +67.1\,\text{mm}$)** 달성 (기립 키 118.5mm 대비 $+22.1\,\text{mm}$ 고공 체공)<br>• **순수 양발 지면 클리어런스 $+18.4\,\text{mm}$ 확보**: 발바닥 지면 완전 분리 이륙(Liftoff) 완벽 달성<br>• **수직 밸런스 100% 보존**: 전복 빈도 $0.00\%$ (75/75 스텝 완주), 정점 Roll $2.81^\circ$, Pitch $5.36^\circ$로 과거 롤 붕괴($+42^\circ$) 및 피치 전복($-45^\circ$) 완전 박멸<br>• 물리 검증 애니메이션 생성 완료 (`docs/media/run88_squat_jump_liftoff.gif`) | [2026-09-18.md](journal/2026-09-18.md#2026-09-18--run-88-스쿼트목표-자세-전환-기반-지면-이륙take-offliftoff-및-공중-체공-학습-환경-설계-및-풀-학습-착수) |
| **2026-09-18** | **Run 87 1,500 iters 완주 및 50Hz BAM 계측: 스쿼트(73.5mm)→점프 목표 자세(116.3mm) 0.18초 순간 전환 및 롤(0.61°)/피치(2.36°) 직립 밸런스 완벽 수렴** | • 4,096-env GPU 풀 학습 1,500 iters(1억 4,745만 스텝) 1시간 13분 완주 후 ONNX 익스포트 및 50Hz BAM 물리 실측 완료<br>• 스쿼트(73.5mm)에서 0.18초(Step 9)만에 $Z=116.3\,\text{mm}$($\Delta Z = +39.8\,\text{mm}$) 점프 목표 자세로 초고속 순간 전환 성공<br>• **회전 편향 완벽 박멸**: Run 86의 측면 롤 붕괴($+42.55^\circ$) $\to$ **$0.61^\circ$ (사실상 $0^\circ$)**, Run 85의 후방 전복($-45.25^\circ$) $\to$ **$2.36^\circ$ (완벽 직립 유지)**<br>• **관절 목표 신전 정밀 도달**: 무릎 $+3.7^\circ / -3.9^\circ$(목표 $0^\circ$ 완전 신전), 발목 $+14.4^\circ / -14.9^\circ$(목표 $\pm 11.5^\circ$ plantar-flexion)<br>• 에피소드 생존율 $100\%$ ($60.00 / 60$ 스텝 만점 완주, 전복 $0.00\%$), 물리 검증 애니메이션 생성 완료 (`docs/media/run87_squat_to_jump_pose.gif`) | [2026-09-18.md](journal/2026-09-18.md#2026-09-18--run-87-1500-iters-완주-및-50hz-bam-계측-스쿼트735mm점프-목표-자세1163mm-018초-순간-전환-및-롤061피치236-직립-밸런스-완벽-수렴) |
| **2026-09-17** | **Run 86 1,500 iters 완주 및 50Hz BAM 계측: 피치 전복 완전 박멸(Pitch -8.8°), 편발 도약으로 인한 측면 롤(+42.6°) 결함 규명** | • Run 86 1,500 iters(1억 4,745만 스텝) 완주 후 ONNX 익스포트 및 50Hz BAM 물리 실측 완료<br>• 피치 전복 완전 박멸 확인: Run 85의 후방 뒤집힘(Pitch $-45.25^\circ$)이 정점 **$-8.86^\circ$로 완벽 제어**되고 발목 과배굴 정상 복원<br>• 새로운 회전 축 결함 포착: 피치가 막히자 좌우(Roll) 축으로 편법 전이되며 우측으로 기울어지는 롤 편향(Roll $+42.55^\circ$) 발생<br>• 3대 원인 규명: ① 좌우 무릎 각도 차이(왼무릎 -475°, 오른무릎 -274°) 짝다리 추진, ② 롤 페널티(-4.0) 부족 및 $V_z$ 보상과의 불균형, ③ `fell_over` 한계각($45^\circ$) 과대 허용<br>• 물리 검증 애니메이션 생성 완료 (`docs/media/run86_jump_demo.gif`) | [2026-09-17.md](journal/2026-09-17.md#2026-09-17--run-86-1500-iters-완주-및-50hz-bam-계측-피치-전복-완전-박멸pitch--88-편발-도약으로-인한-측면-롤426-결함-규명) |
| **2026-09-17** | **Run 85 수직 점프 1,500 iters 완주 및 50Hz BAM 계측: 상체 폴딩 완벽 박멸, 도약고 109.0mm 달성 및 발목 과배굴(+92°) 후방 전복 원인 규명** | • 4,096-env Run 85 GPU 본 학습 1,500 iters 완주 후 ONNX 익스포트 및 50Hz BAM 물리 실측 완료<br>• 최고 도약고 $109.0\,\text{mm}$($\Delta Z = +35.5\,\text{mm}$, Run 84 대비 $+9.1\,\text{mm}$ 상승), $V_{z,\text{max}} = +0.406\,\text{m/s}$, 양발 완전 무접촉 체공(Step 6~8) 달성<br>• 상체 폴딩(Bowing) 완벽 박멸 확인: 고관절 각도 $+74.1^\circ \to +17.2^\circ$로 $57^\circ$ 급감 및 전방 피칭 페널티 $0.0000$ 달성<br>• 후방 전복 결함 원인 규명: 도약 시 발목이 저측 굴곡($+0.45\,\text{rad}$)되지 않고 $+92^\circ$(과배굴)로 들리며 뒤꿈치에 수직 반력이 집중되어 음수 피치 토크($\tau_y < 0$, Pitch $-45.25^\circ$) 유발 적발<br>• 물리 검증 애니메이션 생성 완료 (`docs/media/run85_jump_demo.gif`) | [2026-09-17.md](journal/2026-09-17.md#2026-09-17--run-85-수직-점프-1500-iters-완주-및-50hz-bam-계측-상체-폴딩-완벽-박멸-도약고-1090mm-달성-및-발목-과배굴92-후방-전복-원인-규명) |
| **2026-09-17** | **상체 폴딩 치팅 박멸 및 선형 삼중 신전 복원 (Run 85) 4,096-env GPU 본 학습 가동** | • Run 84의 상체 접기 치팅(Hip $+21^\circ \to +74^\circ$, Pitch $-47^\circ$) 원인 박멸<br>• 선형 정규화 진척도(`triple_ext`) 도입으로 전 구간 $\frac{\partial}{\partial q} \approx 1.2$ 균일 신전 그래디언트 복원 및 $V_z$와의 승산 결합<br>• `hip_bow_penalty`(고관절 전방 굴곡 금지) + `forward_pitch_penalty`($>8^\circ$ 2차 페널티) + `upright`(weight 8.0) 3중 안티 폴딩 체계 가동<br>• 단위 테스트 7/7 통과 및 스모크 테스트(29.2스텝 생존, 조기 사망 극복) 후 4,096-env Run 85 GPU 본 학습 가동 | [2026-09-17.md](journal/2026-09-17.md#2026-09-17--상체-폴딩-치팅-박멸-및-선형-삼중-신전-복원-run-85-4096-env-gpu-학습-가동) |
| **2026-09-17** | **스쿼트 자세 기반 점프(Run 84) 1,500 iters 완주 및 물리 실측 (도약 99.9mm, Vz +0.455m/s, 발 뜸 74.3mm 및 상체 폴딩 원인 규명)** | • Run 84 4,096-env 1,500 iters (1억 4,745만 스텝) 정상 완주 후 50Hz BAM 물리 실측 완료<br>• 스쿼트(73.5mm)에서 폭발 추진으로 $Z_{\text{peak}} = 99.9\,\text{mm}$($\Delta Z = +26.4\,\text{mm}$), $V_{z,\text{max}} = +0.455\,\text{m/s}$, 양발 완전 공중 분리($74.3\,\text{mm}$) 달성<br>• 전방 쏠림(Step 6에서 Pitch $-46.96^\circ$) 정밀 진단: 고관절 후방 신전 목표 오차($0.825\,\text{rad}$) 대비 Gaussian $\sigma=0.30$이 너무 좁아 그래디언트 소멸($e^{-7.56} \approx 0.0005$) + $V_z$ 보상 편법 수령으로 고관절을 앞으로 접는 폴딩(Hip $+21^\circ \to +74^\circ$) 발생 규명<br>• 물리 검증 애니메이션 생성 완료 (`docs/media/run84_jump_demo.gif`) | [2026-09-17.md](journal/2026-09-17.md#2026-09-17--스쿼트-자세-기반-점프-환경-재구축run-84-squat_home_frame-스폰--phase-1-크라우치-제거-및-스모크-테스트-통과) |
| **2026-09-17** | **'쉬기(Rest)' 포즈 정책·미디어 독립 패키징 및 정통 딥스쿼트 기반 2단계 수직 점프(Run 83) 4,096-env GPU 학습 착수** | • Run 79 바닥 엉덩이 좌식 포즈를 `policies/rest.onnx` 및 `docs/media/rest_pose.gif`로 독립 등록<br>• `policies/squat.onnx`를 Run 82 정통 딥스쿼트로 정식 승격 교체<br>• 점프 환경 1단계 웅크림에 정역학 평형해(Knee +1.43, Hip +0.37, Ankle +1.06) 이식 및 삼중 신전(Triple Extension) 정렬<br>• 단위 테스트 7/7 및 64-env 스모크 테스트 무결점 통과 후 4,096-env Run 83 GPU 본 학습 가동 | [2026-09-17.md](journal/2026-09-17.md#2026-09-17--쉬기rest-포즈-정책미디어-독립-패키징-및-정통-딥스쿼트-기반-2단계-수직-점프run-83-4096-env-gpu-학습-착수) |
| **2026-09-17** | **정역학 물리 검증 정통 딥스쿼트(Run 82) 44.6mm 하강 및 발 밀림 1.4mm 지면 완전 고착 검증 완료** | • 발바닥 앞으로 내밀기 및 기립 고착을 배제하고 지면에 발을 100% 밀착한 정통 딥스쿼트 검증<br>• Run 82(`run82_true_squat_planted`) `model_1000.pt` 공식 ONNX 내보내기 및 50Hz BAM 물리 실측 완료<br>• 기립 118.5mm에서 최저 73.9mm(-44.6mm) 딥스쿼트 정확 안착, 발 밀림 좌 1.8mm / 우 1.4mm(완전 고정)<br>• 상체 피치 1.28°(안착 0.71°), 롤 1.42°로 완벽한 수직 직립 유지, 머리 충돌 0회, 평균 보상 59.97점 달성<br>• 물리 검증 애니메이션 생성 완료 (`run82_deep_squat.gif`, 5.25 MB) | [2026-09-17.md](journal/2026-09-17.md) |
| **2026-09-16** | **정역학 IK 기반 물리 검증 정통 딥스쿼트 타깃 도출 및 Run 82 4,096-env GPU 본 학습 가동** | • 기존 착석(Sit) 타깃이 발목 0.0rad로 발바닥을 뒤집는 오류를 수동/정역학 해석으로 규명<br>• 무릎-발목 1:1 역방향 축 상쇄($\Delta q_{\text{ankle}} = \Delta q_{\text{knee}}$) 및 $\text{CoM}_x = 0.0\,\text{mm}$ 평형 조건 수립<br>• 발바닥 수평 오차 $0.00^\circ$, 상체 피치 $0.00^\circ$, 질량중심 수평 오차 $0.00\,\text{mm}$, 고도 $75.0\,\text{mm}$의 정통 딥스쿼트 평형해 도출 및 렌더링 검증 완료 (`solved_squat_75mm_side.png`, `solved_squat_75mm_diag.png`)<br>• `SITTING_TARGET_OVERRIDES` 및 타깃 고도($SIT\_Z=0.075\,\text{m}$) 전면 갱신 후 단위 테스트 8/8 통과<br>• Run 82(`run82_true_squat_planted`) 4,096-env GPU 본 학습 착수 | [2026-09-16.md](journal/2026-09-16.md#2026-09-16--물리-기구학ik-및-com-평형-기반-정통-딥스쿼트-평형해-도출-및-run-82-gpu-학습-가동) |
| **2026-09-16** | **Run 80 발바닥 지면 고정 스쿼트: 발 밀림 억제 성공(1.7mm) 및 기립 고착(Freeze/Do-nothing) 발생** | • Run 79의 발 슬라이딩 치팅을 차단하기 위해 `foot_xy_drift_penalty`(2cm 허용치 초과 페널티) 도입<br>• 4,096-env Run 80 3,000 iters(2억 9,491만 스텝, 2시간 40분) GPU 본 학습 완주<br>• 물리 계측 결과: 발 이동량은 좌 $1.7\,\text{mm}$, 우 $2.1\,\text{mm}$로 완벽 고정되었으나, 강한 페널티(weight 30.0)와 기립 시 안전한 보상 베이슨(18.5점)으로 인해 무릎을 굽히지 않고 뻣뻣하게 서 있는 "기립 고착(Local Optima)" 발생 ($Z_{\text{min}} = 115.4\,\text{mm}$, 변위 $3.2\,\text{mm}$)<br>• 페널티 가중치 완화(30→8) 및 하강 유인 보상 강화(Run 81) 개선 방향 도출 | [2026-09-16.md](journal/2026-09-16.md#2026-09-16--run-80-발바닥-지면-고정-스쿼트-발-밀림-억제-성공-및-기립-고착local-optima-발생) |
| **2026-09-16** | **딥스쿼트(Run 79) 3,000 iters 완주 및 물리 계측 검증 (최저 고도 52.6mm, Pitch 5.2°, 머리 충돌 0회)** | • 4,096-env 딥스쿼트 Run 79(`run79_deep_squat_flat`) 3,000 이터레이션(2억 9,491만 스텝) 정상 완주<br>• `Mean reward` 38.5, 에피소드 생존율 100%(200/200 스텝), 전복/NaN 0건 달성<br>• MuJoCo BAM 물리 롤아웃 실측: 최저 고도 $52.6\,\text{mm}$(기립 118.5mm 대비 65.9mm 깊은 하강), 하강 속도 $-32.8\,\text{mm/s}$ 감속 완충, 직립 피치 $5.24^\circ$ 안착, 무릎 굴곡 $\pm 1.31\,\text{rad}$ 대칭 수렴, 머리/턱 충돌 0회 완전 무결점 검증<br>• 물리 검증 GIF 및 프레임 스냅샷 제작 완료 (`run79_deep_squat.gif`, 2.79 MB) | [2026-09-16.md](journal/2026-09-16.md#2026-09-16--딥스쿼트run-79-3000-iters-완주-및-물리-계측-검증-최저-고도-526mm-pitch-52-머리-충돌-0회) |
| **2026-09-16** | **RTX 5060 VRAM OOM 원인 규명(nconmax 200→60) 및 4,096-env 딥스쿼트(Run 79) GPU 본 학습 가동** | • 딥스쿼트 단독 환경(`Mjlab-Squat-Flat-MicroDuck`) 검증 완료 후 4,096-env GPU 본 학습 가동<br>• 초기 4096 환경 가동 시 RTX 5060 (8 GiB) VRAM OOM 결함 발견: `nconmax=200`으로 인한 협대역 충돌 버퍼(`epa_face`) 과도 할당이 원인임을 정밀 규명<br>• 스쿼트/착석에 충분한 `nconmax = 60`으로 최적화하여 4,096 환경을 8GB VRAM 내에 정상 적재<br>• 단위 테스트 8/8 100% 통과 후 Run 79(`run79_deep_squat_flat`) 4,096-env GPU 본 학습 착수<br>• 초당 28,000+ 스텝, 보상 단조 증가($2.83 \to 3.71$), 무전복/무NaN 정상 수렴 확인 | [2026-09-16.md](journal/2026-09-16.md) |
| **2026-09-15** | **최저 안정 스쿼트(딥스쿼트 착석) 학습 전용 환경 Mjlab-Squat-Flat-MicroDuck 구축 및 검증** | • 도약 전 안정적 스쿼트(최저 고도 착석) 선행 학습 요구사항 반영<br>• 점프 동시 시도로 인한 상체 붕괴를 분리하여, 기립 $\to$ 최저 안정 착석(SIT_Z 0.060m) 전용 스쿼트 환경 구축<br>• `SitStandCommand` 기반 `sit_prob=1.0` 고정 + 100% 기립 리셋 + 에피소드 4.0초 + 하강 속도 제한(-0.05m/s) + 기립 보상 완전 제거<br>• 단위 테스트 8개 전 항목 통과 (`tests/test_squat_cfg.py`)<br>• 64-env 5-이터레이션 스모크 테스트 무결점 완주 (`nan_state: 0.0000`, 모든 페널티 항 음수/0 유지 확인) | [2026-09-15.md](journal/2026-09-15.md#2026-09-15--최저-안정-스쿼트딥스쿼트-착석-학습-전용-환경-mjlab-squat-flat-microduck-구축-및-검증) |
| **2026-09-15** | **Run 77 푸시업 플롭(Push-up Flop) 실패 원인 규명 및 진단 GIF 제작, 승산형 딥스쿼트 + 고관절 신전 반력 CoM 관통(Run 78) 4,096-env GPU 학습 착수** | • 실패 원인 시각적 기록(진단 GIF) 및 완전한 수직 점프 달성을 위한 자율 탐색 체계 가동<br>• Run 77 15개 체크포인트 전수 계측 결과: 전 모델 `Max Pitch: 76.3° ~ 88.8°` 푸시업 플롭(Push-up Flop) 실패 관측<br>• 실패 모드 진단 GIF 렌더링 및 저장 완료 (`run77_failure_analysis_side.gif`, `run77_failure_contact_sheet.png`, `run76_vs_run77_failure_comparison_side.gif`)<br>• 3대 근본 원인 규명: ① 가산합 타협 분지(고관절 틀어져도 67% 수령), ② 도약 시 고관절 후방 신전 결여로 인한 전방 피칭 토크(지면 반력이 CoM 뒤를 통과), ③ 조기 게이트 래치로 인한 탐색 포기<br>• Run 78 전면 개편: 승산형(Multiplicative) 스쿼트 궤적 구속 + 도약 순간 고관절 후방 신전(`hip_ext`) 결합 Triple Extension(Pitch 9.2° 이내 CoM 관통 대칭 반력 제어) + 게이트 스무딩<br>• 단위 테스트 및 스모크 테스트(생존율 정상화, `fell_over` 99.6% 격감, 도약 보상 정상 수신) 통과 후 4,096-env GPU 본 학습 가동 (`task-1753`, `run78_zero_pitch_triple_extension_jump`) | [2026-09-15.md](journal/2026-09-15.md#run-77-전수-물리-계측-푸시업-플롭push-up-flop-실패-원인-규명-및-run-78-개편) |
| **2026-09-15** | **검증 실패 원인 분석 GIF 렌더링, 까치발(Tiptoe) 페이크 점프 규명 및 Run 77 무릎-게이트 안티치트 4,096-env 학습 가동** | • Run 76 실패 분석: `fell_over` 25° 과도한 조임으로 에피소드 평균 길이가 6스텝(0.12초)에 그쳐 도약/비행 보상 경험 0점 전멸 규명<br>• 실패 원인 진단 GIF 애니메이션 렌더링 및 저장 완료 (`run76_failure_head_dive_side.gif`, `run75_failure_forward_flop_side.gif`, `run75_vs_run76_failure_comparison_side.gif`)<br>• 까치발(Tiptoe Rolling) 페이크 점프 규명: 발목이 꺾여 메쉬 중심만 올라가고 발가락은 지면에 붙어있던 현상 적발 및 순수 지면 접촉 0(`Con == 0`) 도약 조건 확립<br>• COM 관통 수직 반력 해 도출: 도약 시 고관절 신전 $+65^\circ$ 유지 하에 무릎/발목을 밀어낼 때 Pitch $9.2^\circ$ (직립)로 $28.7\,\text{mm}$ 순수 도약 물리 증명<br>• Run 77 무릎 게이트 안티치트 아키텍처 개편(`_compute_crouch_gate`, `fell_over` 45° 복원, 가중치 정상화) 및 4,096-env GPU 본 학습 가동 (`run77_knee_gated_true_vertical_jump`) | [2026-09-15.md](journal/2026-09-15.md#1530---검증-실패-원인-분석-gif-렌더링-까치발tiptoe-페이크-점프-규명-및-run-77-무릎-게이트-안티치트-4096-env-학습-가동) |
| **2026-09-15** | **발목 까치발 지면 푸시 및 순수 발 뜸(29.6mm) 확보(Run 75)와 헤드다이브 치팅 박멸(Run 76) 개편** | • 완전한 수직 점프 달성을 위한 자율 탐색 체계 지속<br>• Run 75 전수 물리 실측: `Foot Lift-off = 25.4mm ~ 29.6mm` 확보(Run 74 0.0mm에서 완벽 탈출!) 및 `End Z = 115.2mm`(직립 안착)<br>• 스쿼트 시 상체를 앞으로 고꾸라뜨려 Z를 낮추던 헤드다이브 치팅(Head-dive Cheating) 규명: `fell_over`(65°)가 너무 넓어 60도 이상 엎어져도 안 죽고 보상을 편법 수령함<br>• Nelder-Mead 최적화로 직립 스쿼트 황금 기구학 공식($\Delta q_{\text{hip}} = 1.25 \Delta q_{\text{knee}}$, Trunk Z 77.7mm, Pitch 4.0°) 도출 및 상체 기울기 한계각 25° 하드 락<br>• 4,096-env Run 76 GPU 본 학습 가동 (`run76_perfect_zero_pitch_vertical_jump`) | [2026-09-15.md](journal/2026-09-15.md#1310--1420--발목-까치발-지면-푸시-및-순수-발-뜸29mm-확보run-75와-헤드다이브-치팅-박멸run-76-개편) |
| **2026-09-15** | **천천히 깊은 스쿼트 후 수직 1자 신전 도약 2단계 점프(Run 74) 완성 착수 및 물리 전수 검증** | • Run 73 전수 계측 결과 `Foot Lift-off = 0.0mm` 및 안면 전복 결함 포착: `bad_head_pitch`(5°~35°) 터미네이션 조기 사망 트랩 규명 및 정상화(-35°~+75°)<br>• Run 74 전수 계측 결과 지렛대 역학 한계($Z=46\text{mm}$, 무릎 $80^\circ$ 이상 굴곡 시 0.96Nm 서보 토크로 위로 차고 일어서지 못함) 규명<br>• 기구학적 파워 포지션($Z \approx 78\sim 89\text{mm}$, 무릎 $45^\circ\sim 50^\circ$) 도출 및 고관절 부호 정상화 | [2026-09-15.md](journal/2026-09-15.md) |
| **2026-09-14** | **착지 후 '렉 걸린 듯한 종종거림(16회 탭댄스)' 현상 원인 규명 및 완전 박멸** | • 착지 후 렉 걸린 듯한 종종거림(16회 탭댄스) 현상 원인 규명 및 완전 박멸 요구사항 반영<br>• 정밀 물리 계측 결과 착지 후 좌측 무릎 서보 액션이 $\pm 2.0\text{ rad}$로 매 40ms마다 뱅뱅 진동(Limit Cycle)하며 16회 탭댄스를 추는 현상 실측<br>• 물리적 비행·착지 완충은 Step 24(0.48s)에 이미 완료되나 점프 정책이 1.0s까지 억지로 지상 기립을 맡아 과보정 진동이 발생함을 규명<br>• **핸드오버 타이밍 최적화(0.52s) + 양발 접지 게이트 장착으로 착지 후 발 구름 16회 → 0회(지면 완전 밀착), 액션 진동율 99% 소멸(1.896 → 0.017 rad/s), 도약고 143.6mm 및 직립 115.7mm 100% 보존 완료** | [2026-09-14.md](journal/2026-09-14.md#착지-후-렉-걸린-듯한-종종거림treading-chatter-현상-원인-규명-및-완전-박멸) |
| **2026-09-14** | **점프 시 전방 돌진(+22.7cm) 억제 및 제자리 수직 점프 달성 (Run 59 model_3050 완성)** | • 도약 시 전방 돌진(+22.7cm) 억제 및 제자리 수직 점프 정렬 요구사항 반영<br>• 도약 시 발보다 동체를 3cm 앞으로 내밀며 대각선으로 차는 전방 추진 원인 규명<br>• 전 주기 4중 수직 락 구축: 웅크림 원점 락(`crouch_x_gate`, std 18mm) + 도약 직립 락(`pitch_gate` 10°, `vx_gate` 0.25m/s, `dx_gate` 30mm) + 비행/착지 락(std 80mm) + 전방 벌금 강화(-12.0)<br>• **골든 모델 `model_3050`(`policies/jump.onnx`) 확정: 전방 이동량 +224mm → +86mm(61% 급감), 횡방향 편차 -164mm → -25mm(84% 박멸), Vz +0.26m/s 반토막, 도약고 143.6mm, 착지 후 115.7mm 무전복 직립 안착** | [2026-09-14.md](journal/2026-09-14.md#1250--1315--점프-시-전방-돌진227cm-억제-및-제자리-수직-점프-달성-run-59-model_3050) |
| **2026-09-14** | **원래의 높은 점프 고도(152mm) 100% 복원 및 착지 직립 안착 (Run 58 model_2950 완성)** | • 도약 고도(150~155mm) 유지 및 착지 편향 동시 제어 요구사항 반영<br>• 비행 보상 곱셈 게이트 제거, 도약 비행(+200.0) 및 추진력(+150.0) 보상 질량 4배 확대, 요 벌금 정상화(-2.5)<br>• 가위치기 구간을 최고 체공(Step 12~18)으로 한정하여 착지 전 다리를 모으고, 착지 복귀 보상(+100.0)에 헤딩 및 감속 게이트 결합<br>• **골든 모델 `model_2950`: 도약고 152.0mm(100% 복원), 요 회전 23.9°(42% 감소), 착지 후 115.5mm 완벽 직립 안착** | [2026-09-14.md](journal/2026-09-14.md#1210--1245--원래의-높은-점프-고도152mm-100-복원-및-착지-직립-안착run-58-model_2950-달성) |
| **2026-09-14** | **공중 요(Yaw 42°) 회전 및 우측 14cm 드리프트 결함 완벽 해결 (Run 55 model_2900 제자리 수직 점프 완성)** | • 롤 편향 억제 이면에 발생한 요(Yaw 42°) 회전 및 횡방향(14cm) 드리프트 결함 식별<br>• `jump_yaw_penalty`(-25.0) + `jump_lateral_drift_penalty`(-20.0) + `feet_lateral_rail_penalty`(-20.0) + 요 게이트(10°) 신설 및 4,096-env 완주<br>• 체크포인트 전수 스윕 평가: 횡방향 쏠림 13.2cm → 2.4cm(82% 급감), 착지 횡오차 +1.2mm, 착지 요 0.09°, 도약고 142.7mm, 착지 후 115.9mm 기립 | [2026-09-14.md](journal/2026-09-14.md#1035--1045--공중-요yaw-42-회전-및-우측-14cm-드리프트-결함-발견-및-제자리-수직-점프-규제run-55-착수) |
| **2026-09-14** | **4,096 환경 Run 54 후반부 완주(Iter 4099, Reward 40.31 신기록) 및 체크포인트 전수 스윕·골든 모델 채택** | • 2026-09-11 중단 지점(`model_2800.pt`)에서 1,300 iters 추가 완주(총 1억 2,779만 스텝 누적)<br>• **평균 보상 40.31(역대 최고치), 생존율 50/50 만점, 머리 이탈/전복/NaN 0건 완주**<br>• 체크포인트(2800~4099) 물리 전수 스윕 평가 및 최적 핸드오버 모델 선별<br>• **골든 체크포인트 `model_2800.pt`(`policies/jump.onnx`) 확정: 도약고 152.1mm, Vz +0.769m/s, 정점 롤 -0.3°, 착지 후 115.9mm 무흔들림 완벽 기립 안착 (추론 단위 테스트 100% 통과)**<br>• D:\ 루트 임시 파일 6개 안전 정리 완료 | [2026-09-14.md](journal/2026-09-14.md#0839--0845--4096-환경-run-54-완주iter-4099-reward-4031-신기록-및-체크포인트-물리-전수-스윕골든-모델-채택) |
| **2026-09-11** | **대화형 뷰어 점프 전복 증상 재현 원인 정밀 격리 & 제어 지연·접촉 마찰 조건별 안정성 규명** | • 대화형 뷰어 점프 시 안면 전복(고꾸라짐) 증상 정밀 격리 테스트 수행<br>• 액추에이터 제어 지연 버퍼(`_jump_action_lag`) 미적용 시 도약 착지 단계에서 피치 $+83.0^\circ$로 100% 전복됨을 규명<br>• 접촉 마찰/초기 조건 144개 전수 탐색 결과 특정 고마찰($\mu \ge 1.5$) 및 지연 누락 조건에서 39건의 전복 발생 확인 및 세션 재시작/환경 격리 절차 확립 | [2026-09-11.md](journal/2026-09-11.md#1740--1755--대화형-뷰어-점프-실행-시-전복-증상-재현-원인-정밀-격리-및-액추에이터-제어-지연latency-영향-규명) |
| **2026-09-11** | **대화형 시뮬레이터 착지 후 쏠림 및 고꾸라짐(전복) 결함 해결 (1.0s 완주 핸드오버)** | • 뷰어 점프 시 도약 후 착지 직후 로봇이 한쪽으로 쏠리며 안면 전복(Pitch +53.7°, Roll +14.4°)되는 결함 100% 재현<br>• 원인 진단: 점프 정책 학습 사이클(1.0s, 50스텝) 대비 뷰어 `jump_duration`이 0.60s로 조기 차단되어 착지 충격 흡수 및 다리 모으기(`jump_landing_rest`) 도중 불완전한 상태에서 `standing`으로 강제 이양 + 뷰어 벽시계 시간 차감 불일치<br>• **`jump_duration = 1.0s` 정상화 + 물리 제어 스텝(`control_dt=0.02s`) 동기화 + 핸드오버 액션 리셋으로 착지 후 롤 편향 $0.7^\circ$(95% 감소), 피치 $2.3^\circ$(96% 억제), 115.7mm 무흔들림 완벽 직립 안착 달성 (전복률 0%)** | [2026-09-11.md](journal/2026-09-11.md#2026-09-11--대화형-시뮬레이터-착지-후-쏠림-및-고꾸라짐전복-결함-원인-규명-및-10s-완주-핸드오버-정상화) |
| **2026-09-11** | **대화형 시뮬레이터(`infer_policy.py`) 점프 미발동 결함 해결** | • 뷰어 기립 상태에서 점프 발동 시 $Z=116.4\text{mm}$에 갇혀 도약하지 못하는 결함 100% 재현<br>• 원인 진단: 기립 정책의 목 숙임(-0.12rad)이 정규화기 $-12\sigma$ OOD로 작용하여 신전 토크 85% 차단 + 잔여 last_action + 0지연 물리 괴리<br>• **머리 관측 중립화 + last_action 초기화 + 1스텝 제어 지연 유지로 $Z=151.9\text{mm}$ 폭발적 도약, $V_z=+0.66\text{m/s}$, 양발 체공 7.9cm/4.2cm, $116.1\text{mm}$ 기립 복귀 달성** | [2026-09-11.md](journal/2026-09-11.md#2026-09-11--대화형-시뮬레이터infer_policypy-점프-미발동-결함-원인-규명-및-해결) |
| **2026-09-11** | **도약·비행 중 관상면 롤 편향(17.8°) 박멸 및 완벽 수직 기립 가위 점프 완성 (Run 54)** | • 직전 Run 53 도약 및 비행 중 우측 롤 편향(+17.8°) 원인 규명<br>• `jump_roll_tilt_penalty`(-30.0) + $\text{std}=8^\circ$ 롤 게이트(도약/비행/스플릿 보상 곱연산) + 직립 보상 강화($4\to 15$)<br>• **최대 롤 편향 $17.8^\circ \to 4.8^\circ$(73% 급감), 정점 롤 편향 $-0.3^\circ$(완전 수평 비행), 도약 속도 $+0.769\text{ m/s}$, 양발 지상고 86mm/69mm, 착지 후 118.2mm 완벽 기립** (Run 54, model_2800) | [2026-09-11.md](journal/2026-09-11.md#2026-09-11--도약-및-비행-중-관상면-롤-편향roll-tilt-178-원천-제거-및-완벽한-수직-기립-가위-점프-달성-run-54-run54_coronal_upright_split) |
| **2026-09-11** | **진짜 양발 공중 가위치기 점프 완성 (Run 53)** | • Run 52 한 발 도약/후방 다리 미분리 결함 규명 및 요구사항(양발 완전 공중 분리 및 후방 다리 굴곡 차올림) 수립<br>• 양발 곱(`front_reach * rear_reach`) 보상 및 발목 까치발 억제 게이트 구축<br>• **역대 최고 보상 33.31, 도약고 169.7mm, 양발 최저 지상고 143.0mm(바닥 끌림 완전 소멸), 전후 분리 81.3mm 양발 공중 가위치기 완성** (Run 53, model_2599) | [2026-09-11.md](journal/2026-09-11.md#1348--1515--run-53-양발-곱bilateral-product-보상-기반-진짜-양발-공중-가위치기-완성) |
| **2026-09-11** | **뒷발 지면 끌림(한 발 도약) 결함 해결 및 양발 완전 공중 분리 가위치기 완성 (Run 52)** | • 오른발 끌림 역학 규명(조기 이륙 비대칭 & 지면 피벗 편법)<br>• `foot_height_symmetry_penalty`(40.0) + `elevation_gate`(양발 고도 게이트) + 연속 방향성 스플릿 그래디언트 구축<br>• **왼발 59.2mm / 오른발 29.8mm(지면 끌림 0) 양발 완전 공중 부양, Vz +0.609m/s, 머리 오차 6.4°(Run 12 8.3°보다 꼿꼿), 착지 115.9mm 완벽 기립** (Run 52, model_1100) | [2026-09-11.md](journal/2026-09-11.md#2026-09-11--뒷발-지면-끌림한-발-도약-결함-해결-및-양발-완전-공중-분리-가위치기-완성-run-52-run52_signed_stagger_split) |
| **2026-09-11** | **머리 투석기 치팅(73° 꺾임/충돌) 박멸 및 Run 12 베이스 가위 점프 복원 (Run 49)** | • 독립 물리 평가기(`eval_jump_fitness.py`) 도입 및 과거 정책 결함(머리 73° 처박기) 규명<br>• Run 12(`model_349`) 기반 웜스타트 + `bad_head_pitch` 하드 킬 + 머리 억제 복원<br>• **머리 오차 7.2°(직립 유지), 머리 충돌 0회, Vz +0.588m/s, 착지 0.4° 기립 전 항목 합격** (Run 49, model_750) | [2026-09-11.md](journal/2026-09-11.md#2026-09-11--머리-투석기-치팅73-꺾임충돌-박멸-및-run-12-베이스-가위-점프-복원-run-49-run12_split_jump) |
| **2026-09-11** | **발레 그랑 주테(Grand Jeté) 스플릿 점프 완성 (Run 48)** | • 7.4V XL330 서보 역기전력(Back-EMF) 한계($V_z \le 0.65\text{ m/s}$) 입증<br>• 지면 추진 시 대칭 보존 + 공중 체공 게이트 스플릿 분리<br>• 실측 6.2cm 클리어런스 & 보상 119점 신기록 달성했으나 머리 73.3° 꺾임 결함 사후 규명 | [2026-09-11.md](journal/2026-09-11.md#2026-09-11--모터-동역학-한계-규명-및-발레-그랑-주테grand-jeté-스플릿-점프-완성-run-48) |
| **2026-09-11** | **가위치기(스플릿 착지) 전방 쏠림 극복 (Run 47)** | • 전후 발레 스플릿(가위치기) 착지 기구학 규명 및 대칭 규제 완화<br>• 전후 지지면 4배 확장(2.5→9.6cm)으로 착지 전복률 0% 달성 (Run 47, model_2050) | [2026-09-11.md](journal/2026-09-11.md#2026-09-11--가위치기스플릿-점프-착지로-전방-쏠림-완벽-극복-및-전후-지지면-4배-확장-run-47) |
| **2026-09-11** | **앞발 뻗기·가위차기 치팅 원천 차단 및 대칭 기립 복원 (Run 46)** | • 시상면 발 위치 페널티 도입 및 `action_std` 폭발(30.8→1.48) 완전 억제 | [2026-09-11.md](journal/2026-09-11.md#2026-09-11--앞발-뻗기가위차기-치팅-원천-차단-및-안정적-착지-기립-복원-eureka-gen-10-run-46) |
| **2026-09-10** | **Eureka Gen 6→9: 보상 구조 재설계 (Run 42~45)** | • 곱셈 붕괴 → 가산 구조 → Running-max 절대 높이 순차 개선<br>• Gen 9 지표상 신기록 달성했으나 앞발 뻗기/가위차기 치팅 및 분산 폭발(30.8) 발견 | [2026-09-10.md](journal/2026-09-10.md) |
| **2026-09-09** | **지속시간 버그 정상화 & 최고 고도(6.7cm) 달성 (Run 22~41)** | • 1.0s 경계 전복 버그 규명 및 0.48s 전환 정상화<br>• Height-First 보상(Run 41)으로 **실측 6.7cm 체공 & 착지 0.1° 완벽 기립** 달성 | [2026-09-09.md](journal/2026-09-09.md) |
| **2026-09-08** | **Windows 환경 구축 & 점프(CMJ) 기초 (Run 1~21)** | • RTX 5060 GPU 가속(cu128) 및 4096-env 학습 성공<br>• 5단계 카운터무브먼트 점프(CMJ) 프레임워크 수립 (Run 12 최고 직립 자세 달성) | [2026-09-08.md](journal/2026-09-08.md) |
| **2026-09-07** | **Mac mini 환경 구축 & CPU 분산 학습** | • Ray 기반 멀티워커 CPU 분산 학습 환경 검증<br>• MJCF 씬 로딩 및 duck-body 시뮬레이터 검증 | [2026-09-07.md](journal/2026-09-07.md) |

---

## 날짜별 상세 목차 (Detailed Index) — 최신순(내림차순) 정렬

### [2026-11-17 — Run 10~12: 발레 까치발 4-DOF 머리 고정·본체 좌표계 대칭 교차 보행 완성 및 과잉 탐색 노이즈(`std 0.58→0.20`) 규명](journal/2026-11-17.md#2026-11-17--run-1012-발레-까치발-4-dof-머리-고정본체-좌표계-대칭-교차-보행-완성-및-과잉-탐색-노이즈std-058020-규명)
- 본체 좌표계 평가(`L-R_x_b`, 4축 머리 `p2p`)로 `Run 10`(평발 `Align=-0.01` 정지 우회로) 폐기 후 `Run 08 model_200.pt`에서 4-DOF 머리 고정·이륙 램프·교차 게이트 적용 `Run 11` 350 iters 및 `std_param <= 0.20` 클램프 `Run 12` 150 iters 완주
- 최종 선정 **`run12_model_100.onnx`** (`Mean reward 234.80`, `ep_len 933.82`, `nan_state: 0`): CPU BAM `lag=0/1` 전복 `0`건, `Walk(0.08/0.12)` 발목 `65°`, `Align 0.71`, `14~16 sw` (`2.8~3.2 Hz`), `L-R_x_b [-13.1, +18.8] mm` 대칭 교차, **머리 4축 진동 `<= 0.5°`** 달성 및 [ballet_tiptoe_walk.gif](media/ballet_tiptoe_walk.gif) 갱신 완료 (`policies/ballet.onnx`, `policies/ballet_run12_model100.onnx`, `policies/ballet_run12_model100.pt` 보존 및 로컬 커밋; `Stand`/`Back`/`Strafe` 일부 잔여 드리프트는 정직하게 기록)

### [2026-11-16 — Run 06 (+1,000 iters 이어학습): 무릎 폄 게이트·머리 자세 제약으로 정통 대칭 En Pointe 보행 완성](journal/2026-11-16.md#2026-11-16--run-06-1000-iters-이어학습-무릎-폄-게이트머리-자세-제약으로-정통-대칭-en-pointe-보행-완성)
- 직선 무릎 게이트(`ballet_ankle_tiptoe`/`tall_trunk`/`hip_centering`) + `ballet_head_poise`(-5.0) + `ballet_flat_foot`(-5.0) 적용해 Run 05 `model_1199.pt`에서 `1199→2198` 완주 (51.5분, `mean_reward 333.71`, `nan_state: 0`)
- TensorBoard: `ballet_flat_foot` `-1.0938→-0.0291`, `ballet_straight_knees` `0.2191→2.2827`, `head_pose_bias` `-0.6304→-0.0563`, `Mean symmetry loss` `0.0043`
- `mjlab` 16-env `0/16` 전복, CPU BAM(`lag=1`, 20 ms) 실측: `Stand(0)` 정지(`+0.004 m/s`), 발목 `66.8°`, 무릎 `0.2°`, 키 `128.9 mm`, 머리 숙임 `+0.4°`, 전진/후진/좌우/양방향 회전(`+0.457`/`-0.502 rad/s`) 교대 스텝 확인 (`docs/media/ballet_tiptoe_walk.gif` 갱신). 단 `lag=0`/`lag>=3`은 초기 기립 전복 (`--delay 1` 사용)

### [2026-11-16 — Run 05 대칭 까치발 보행 재학습(1,200 iters): 좌우 교대 보행 복원 및 무릎 굽힘 평발·목 숙임 우회로 규명](journal/2026-11-16.md#2026-11-16--run-05-대칭-까치발-보행-재학습1200-iters-좌우-교대-보행-복원-및-무릎-굽힘-평발목-숙임-우회로-규명)
- `ballet_hip_centering`(19.4°), `ballet_hip_stagger`(-4.0), `ballet_gait_symmetry`(-1.5), `SYMMETRY_CFG` 적용 후 `velocity2/441tzs6d_3750`에서 1,200 iters 완주 (60.9분)
- Direct Forward 시 좌우 대칭 교대 보행(`HipFlex L=19.7° / R=19.7°`, `sign_changes=9`)을 달성했으나 `Stand` 시 무릎 `43°` 평발 웅크림(`TiptoeAlign=0.00`, `Z=95.6 mm`) 및 `neck_pitch -34.6°` 숙임 우회로 발견

### [2026-11-16 — 발레 까치발 걸음 Run 04 (+1,500 iters 이어학습): Yaw 편향·우회전 결함 해소 및 커리큘럼 완주](journal/2026-11-16.md#2026-11-16--발레-까치발-걸음-run-04-1500-iters-이어학습-yaw-편향우회전-결함-해소-및-커리큘럼-완주)
- `track_yaw_fine`(2.0, std 0.35), `foot_slip`(-0.15), `turn_in_place_min_frac=0.2` 추가 후 Run 03 `model_999.pt`에서 4,096-env `999→2498` 완주 (74.9분, `nan_state: 0`)
- TensorBoard: `track_angular_velocity` `0.3075→0.5922`, `error_vel_yaw` `2.1482→1.1479`, `mean_action_acc` `0.6490→0.4388`, 전 커리큘럼 최종 단계 완주
- CPU BAM 실측: 발목 `68.2°`, 무릎 `0.7°`, 키 `129.1 mm`, `TurnL`/`TurnR` `+0.526`/`-0.704 rad/s`, `Forward(0.14)` `+0.138 m/s`, `Stand(0)` yaw 드리프트 `-0.027 rad/s`(전진 `+0.053 m/s` 잔존). `docs/media/ballet_tiptoe_walk.gif` 갱신

### [2026-11-16 — 발레 까치발 걸음 Run 03 사후 물리 계측 및 잔여 커리큘럼·Yaw 편향 진단](journal/2026-11-16.md#2026-11-16--발레-까치발-걸음-run-03-사후-물리-계측-및-잔여-커리큘럼yaw-편향-진단)
- Run 03(`2026-11-04_17-11-30_run03_ballet_en_pointe`, 커밋 `bca2650f`) 사후 실측: 발목 `67.3°`, 무릎 `-0.2°`, 키 `129.1 mm`로 en-pointe 보행 형성
- 커리큘럼 절반 중단(`action_rate_weight -0.4`, `standing_envs 0.10`) 및 좌회전 yaw 편향(`Stand +0.177 rad/s`, `TurnR -0.078 rad/s`) 진단

### [2026-11-04 — 발레 까치발 걸음 Run 01 & Run 02 학습, GIF 렌더링 검증 및 국소 최적해 분석](journal/2026-11-04.md)
- Run 01: 발목 37.1°, 키 115.8mm, dx = -0.6mm (제자리 서기 및 HOME 대비 차이 미미)
- Run 02: 4,096-env 1,000 iters (53분 22초). 전진 보행 dx = +224.2mm, 무릎 0.4° 곧게 폄, 키 118mm. 발목 18.1° 평발 보행 국소 최적해 규명

### [2026-10-02 — Run 97 중단, Run 98은 고관절을 평균에 넣어 model_17897에서 재개](journal/2026-10-02.md)
- Run 97 `fell_over` 5→43에서 중단. Run 98 iter 17899, `fell_over` 5.2, rise 6.36

### [2026-10-02 — Run 97 착수: 기립 구간에 고관절 부호를 곱함](journal/2026-10-02.md)
- `model_17897`에서 4,096-env +2500 iter. iter 17899, `nan_state` 0, `fell_over` 4.0

### [2026-10-02 — Run 96 완주: 착지 유지, 오른 고관절이 반대로 접힌 채 99 mm](journal/2026-10-02.md)
- 최종 Z 98.1 mm, roll −0.34°, 무릎 +36°/−30°, 고관절 −34°/−10°. GIF `docs/media/run96_jump_eval.gif`

### [2026-10-01 — Run 96 착수: 착지 웅크림을 기립 무릎 기울기 위로](journal/2026-10-01.md)
- `std_stand_knee` 0.60. `model_15398`에서 4,096-env +2500 iter. iter 15399, `nan_state` 0, `fell_over` 10.6

### [2026-10-01 — Run 95 완주: 착지는 섰고, 기립은 무릎 30°에서 멈춤](journal/2026-10-01.md)
- `fell_over` 10.6, 에피소드 70스텝. 실측 최종 Z 102 mm, roll 0.46°, 무릎 +35°/−30°. GIF `docs/media/run95_jump_eval.gif`

### [2026-10-01 — Run 95 착수: model_12899에서 양발 하중 쿠션, +2500 iter](journal/2026-10-01.md)
- `model_12899`에서 4,096-env +2500 iter. iter 12906 시점 3.0 s/iter, `nan_state` 0, 쿠션 0.122, `fell_over` 149

### [2026-10-01 — Run 94 전복 원인은 한발 지지. 쿠션은 양발 하중일 때만](journal/2026-10-01.md)
- `model_12899` step 15–21: 오른발 0 N, 높이 44 mm, roll은 아직 약 0°. 무릎 덤프는 종료 이후
- 쿠션은 양발 하중 나눔일 때만. 발 높이 차는 퍼텐셜. 테스트 13개 통과, 스모크 쿠션 1.06→0.11. Run 95 미착수

### [2026-10-01 — Run 94 완주: 착지 무릎은 대칭, step 27에서 여전히 전복](journal/2026-10-01.md)
- iter 12899 종료. `fell_over` 141, 에피소드 길이 29.4스텝, rise 보상 0.141
- 실측 step 24까지 무릎 대칭(+26°/−25°). step 27에 왼무릎이 풀리며 roll +28° 전복. 비행 중 발 클리어런스 17.4 mm

### [2026-10-01 — Run 93 짝다리 착지 실측 후 쿠션 무릎 대칭 점수, Run 94 착수](journal/2026-10-01.md)
- Run 93 `model_10400` 실측: 정점 134.7 mm, 비행 중 발 클리어런스 15.4 mm, step 24 roll −22.5° 전복
- 쿠션 무릎 점수를 좌(+)/우(−) 곱세와 대칭 가우시안으로 교체. action_rate 증액은 iter 14000 이후로 연기
- Run 94 4,096-env 학습 착수 (`model_10400` +2500 iter, 목표 iter 12900)

### [2026-09-30 — Run 92 물리 실측 분석(발 클리어런스 47.3mm 대성공, 무릎 대칭 부호 버그 규명) 및 Run 93 4096-env 대칭 점프 학습 착수](journal/2026-09-30.md)
- Run 92 50Hz BAM 물리 실측 완료: 최대 발 클리어런스 **47.3mm (목표 35mm 초과 달성, 14.3배 향상)** 및 $\Delta Z = +67.6\,\text{mm}$ 공중 체공 검증
- 착지 전복 원인 규명: `jump_landing_rise_reward`에서 좌우 무릎 대칭 부호 누락으로 Left knee 과신전 짝다리 유발 버그 특정
- `mdp.py` 및 `microduck_jump_env_cfg.py` 대칭성 버그 수정 및 `tests/test_jump_symmetry.py` 회귀 테스트 통과
- 64-env 5-iter 웜스타트 스모크 테스트 무결점 통과 후 안정 체크포인트 `model_8700.pt` 기반 Run 93 4,096-env GPU 본 학습 가동 (Task ID: `task-152`)

### [2026-09-29 — Run 92: 공중 발 클리어런스(Foot Clearance 35mm), 무릎 Tuck 해제 및 평면 기립 안착 환경 구축·스모크 통과](journal/2026-09-29.md)
- Run 91 물리 실측에서 규명된 발 뜸 한계(3.3mm) 및 착지 후 발 종종거림(Foot Shuffling) 2대 결함 해결 환경 구축
- `squat_to_jump_pose`를 도약 구간(Step $\le 14$, $t \le 0.28\,\text{s}$)으로 한정하여 공중 무릎 Tuck 및 착지 평면 발목 복귀 허용
- `jump_foot_clearance_reward`(weight 15.0, Target 35mm) 신설로 양발 체공 시 공중 발 끌어올림 유도
- `jump_landing_rise_reward`에 $HOME\_FRAME$ 발목 각도($\pm 0.453\,\text{rad}$) 슬루 정렬 및 양발 대칭 접지 항을 결합하여 짝다리/종종거림 원천 차단
- 단위 테스트 7/7 및 Run 91 `model_8450.pt` 웜스타트 스모크 테스트 무결점(`fell_over: 0.0000`, `jump_foot_clearance: +0.1138`, `action_rate: -0.05`) 통과

### [2026-09-21 — Run 91 8,450 iters 완주 및 50Hz BAM 물리 실측: 양발 완전 체공 복원, Vz=+0.568m/s 신기록 달성 및 발 뜸(3.3mm)·발 종종거림 한계 규명](journal/2026-09-21.md)
- 4,096-env Run 91 8,450 iters 완주 (`model_8450.pt` 공식 ONNX 내보내기 및 50Hz BAM 물리 실측 완료)
- **양발 동시 체공 복원**: `both_airborne` 센서 및 `anti_tiptoe`(-6.0)로 오른발 15N 지렛대 치팅 완전 박멸, Step 6~7/10에서 양발 접촉력 0.00N 달성
- **수직 추진력 극대화**: $V_{z,\text{max}} = +0.568\,\text{m/s}$ (역대 최고 가속 경신), 정점 $125.5\,\text{mm}$ ($\Delta Z = +52.0\,\text{mm}$)
- **착지 완충 및 호핑 0회 유지**: 완충 딥 $14.2\,\text{mm}$, 기립 $112.6\,\text{mm}$ 무전복 안착(생존율 100%), 리바운드 호핑 0회 박멸 유지
- **2대 한계 규명**: `squat_to_jump_pose` 무제한 켜짐으로 공중 Tuck 차단되어 발바닥 클리어런스가 $+3.3\,\text{mm}$에 그치고, 발목 타깃 충돌($11.5^\circ$ vs $25.9^\circ$)로 착지 후 발 종종거림(Foot Shuffling) 발생

### [2026-09-21 — Run 90 50Hz BAM 물리 실측 완료: 지면 박차는 속도 극대화(Vz=+0.512m/s), 착지 충격 완충(Cushion 28.0mm), 기립 안착 및 리바운드 호핑 완전 박멸(0회) 달성](journal/2026-09-21.md)
- Run 90 4,096-env 5,655 iters 완주 (`model_5650.pt` 공식 ONNX 익스포트 및 50Hz BAM 물리 실측 완료)
- **지면 박차는 속도 극대화**: $V_{z,\text{max}} = +0.512\,\text{m/s}$, 정점 도약고 $137.9\,\text{mm}$ ($\Delta Z = +64.4\,\text{mm}$), 양발 지면 분리 클리어런스 $+16.3\,\text{mm}$
- **착지 무릎 충격 완충 (Landing Cushion)**: 착지 순간 무릎 굴곡 및 고도 딥($28.0\,\text{mm}$, 최저 $109.9\,\text{mm}$)으로 충격 부드럽게 흡수
- **스쿼트 복귀 기립 안착 (Rise & Stand)**: 완충 후 부드럽게 기립($111.0\,\text{mm}$)으로 복귀하여 $t \ge 0.36\,\text{s}$부터 정숙 정지
- **리바운드 호핑 완전 박멸**: 착지 후 다중 홉 **0회 (0회 완전 박멸)**, 전복률 $0.00\%$, Roll $1.19^\circ$, Pitch $2.25^\circ$ 달성

### [2026-09-18 — Run 90: 슬루 궤적(Slewed Landing-to-Stand) 보상 개편으로 30스텝 절벽 극복 및 완벽한 기립 안착 4,096-env 학습 착수](journal/2026-09-18.md#2026-09-18--run-90-슬루-궤적slewed-landing-to-stand-보상-개편으로-30스텝-절벽-극복-및-완벽한-기립-안착-4096-env-학습-착수)
- Run 89 30스텝 하드 컷오프 절벽 및 보상 그래디언트 소멸(전복 자살 치팅) 원인 정밀 규명
- 착지 완충(Step 15~38) 페이드아웃 + 스쿼트에서 일어나듯 기립하는 슬루 궤적(Step 25~50 동안 $Z: 0.100 \to 0.118\,\text{m}$, 무릎 $-0.40 \to 0.0\,\text{rad}$) 보상 설계
- 단위 테스트 7/7 및 64-env 스모크 테스트 무결점 통과(`fell_over: 0.0000`, `jump_landing_rise: 1.5982`, 75스텝 완주)
- 4,096-env GPU 풀 학습 정상 가동 (Task ID: `task-2613`, 2.96초/iter, `fell_over: 0.0000`, 순항 중)

### [2026-09-17 — '쉬기(Rest)' 포즈 정책·미디어 독립 패키징 및 정통 딥스쿼트 기반 2단계 수직 점프(Run 83) 4,096-env GPU 학습 착수](journal/2026-09-17.md#2026-09-17--쉬기rest-포즈-정책미디어-독립-패키징-및-정통-딥스쿼트-기반-2단계-수직-점프run-83-4096-env-gpu-학습-착수)
- Run 79 바닥 엉덩이 좌식 포즈를 `policies/rest.onnx` 및 `docs/media/rest_pose.gif`로 독립 등록
- `policies/squat.onnx`를 Run 82 정통 딥스쿼트로 정식 승격 교체
- 점프 환경 1단계 웅크림에 정역학 평형해(Knee +1.43, Hip +0.37, Ankle +1.06) 이식 및 삼중 신전(Triple Extension) 정렬
- 단위 테스트 7/7 및 64-env 스모크 테스트 무결점 통과 후 4,096-env Run 83 GPU 본 학습 가동

### [2026-09-17 — 정역학 물리 검증 정통 딥스쿼트(Run 82) 44.6mm 하강 및 발 밀림 1.4mm 지면 완전 고착 검증 완료](journal/2026-09-17.md)
- 발바닥 앞으로 내밀기(슬라이딩) 및 기립 고착을 배제하고 지면에 발을 100% 밀착한 정통 딥스쿼트 검증
- Run 82(`run82_true_squat_planted`) `model_1000.pt` 공식 ONNX 내보내기 및 50Hz BAM 물리 실측 완료
- 기립 118.5mm에서 최저 73.9mm(-44.6mm) 딥스쿼트 정확 안착, 발 밀림 좌 1.8mm / 우 1.4mm(지면 흡착 완전 고정)
- 상체 피치 1.28°(안착 0.71°), 롤 1.42°로 완벽한 수직 직립 유지, 머리 충돌 0회, 평균 보상 59.97점 역대 최고점 달성
- 물리 검증 애니메이션 생성 완료 (`run82_deep_squat.gif`, 5.25 MB)

### [2026-09-16 — 딥스쿼트(Run 79) 3,000 iters 완주 및 물리 계측 검증 (최저 고도 52.6mm, Pitch 5.2°, 머리 충돌 0회)](journal/2026-09-16.md#2026-09-16--딥스쿼트run-79-3000-iters-완주-및-물리-계측-검증-최저-고도-526mm-pitch-52-머리-충돌-0회)
- 4,096-env 딥스쿼트 Run 79(`run79_deep_squat_flat`) 3,000 이터레이션(2억 9,491만 스텝) 정상 완주
- `Mean reward` 38.5, 에피소드 생존율 100%(200/200 스텝), 전복/NaN 0건 달성
- MuJoCo BAM 물리 롤아웃 실측: 최저 고도 $52.6\,\text{mm}$(기립 118.5mm 대비 65.9mm 깊은 하강), 하강 속도 $-32.8\,\text{mm/s}$ 감속 완충, 직립 피치 $5.24^\circ$ 안착, 무릎 굴곡 $\pm 1.31\,\text{rad}$ 대칭 수렴, 머리/턱 충돌 0회 완전 무결점 검증
- 물리 검증 GIF 및 프레임 스냅샷 제작 완료 (`run79_deep_squat.gif`, 2.79 MB)

### [2026-09-16 — RTX 5060 VRAM OOM 원인 규명(nconmax 200→60) 및 4,096-env 딥스쿼트(Run 79) GPU 본 학습 가동](journal/2026-09-16.md)
- 딥스쿼트 단독 환경 검증 완료 후 4,096 환경 GPU 본 학습 착수
- `nconmax=200`으로 인한 8GB VRAM 초과(OOM) 문제 규명 및 스쿼트에 충분한 `nconmax=60` 최적화
- 단위 테스트 8/8 통과 후 Run 79(`run79_deep_squat_flat`) 4,096-env GPU 본 학습 정상 가동
- 초당 28,000+ 스텝, 보상 단조 증가($2.83 \to 3.71$), 무NaN/무전복 순항 확인

### [2026-09-15 — 최저 안정 스쿼트(딥스쿼트 착석) 학습 전용 환경 Mjlab-Squat-Flat-MicroDuck 구축 및 검증](journal/2026-09-15.md#2026-09-15--최저-안정-스쿼트딥스쿼트-착석-학습-전용-환경-mjlab-squat-flat-microduck-구축-및-검증)
- 동작 분리 전략에 따른 최저 딥스쿼트 단독 학습 요구사항 반영
- 점프 동시 시도로 인한 안면 전복/헤드다이브 문제 분리 $\to$ 기립에서 딥스쿼트(Z=0.060m) 착석 단독 환경 구축
- `microduck_sitstand_env_cfg.py` 기반 `sit_prob=1.0` 고정 + 100% 기립 리셋 + 에피소드 4.0s + 하강 속도 제한 + 기립 보상 완전 제거
- `tests/test_squat_cfg.py` 8개 전 항목 통과 및 64-env 5-이터레이션 스모크 테스트 무결점 완주 (`nan_state: 0.0000`)

### [2026-09-15 — 천천히 깊은 스쿼트 후 수직 1자 신전 도약하는 2단계 점프(Run 70) MDP 전면 개편 및 GPU 학습](journal/2026-09-15.md)
- 2단계 정통 수직 점프(스쿼트 하강 후 1자 신전 도약) 요구사항 반영
- 기존 점프의 3대 치팅 및 한계(0.16s 찰나 웅크림, 공중 클리어런스 가위치기 치팅, 상체 머리 무게 불균형) 원인 규명
- 물리 시뮬레이션 지오메트리 실측: 무릎 75° 굴곡 + 고관절/발목 협응 시 Z=77.6mm(40mm 깊은 스쿼트) 및 피치 -2.6° 직립 균형 입증
- 3대 핵심 보상 구축: 천천히 깊게 앉는 슬루 웅크림(`jump_slewed_crouch`, -11.5cm/s) + 1자 신전 도약(`jump_vertical_extension`) + 공중 1자 다리 뻗기(`jump_straight_flight`)
- 에피소드 1.2s(60스텝) 확장, 단위 테스트(8/8) 통과, 4,096-env Run 70 GPU 본 학습 착수

### [2026-09-14 — 공중 요(Yaw 42°) 회전 및 우측 14cm 드리프트 결함 발견 및 제자리 수직 점프 규제(Run 55) 착수](journal/2026-09-14.md#1035--1045--공중-요yaw-42-회전-및-우측-14cm-드리프트-결함-발견-및-제자리-수직-점프-규제run-55-착수)
- 3D 궤적 전수 계측 결과 롤 억제 이면에 요(Yaw 42°) 회전 및 Y축 14cm 드리프트 편법 적발
- `jump_yaw_penalty`(-25.0) + `jump_lateral_drift_penalty`(-20.0) + `feet_lateral_rail_penalty`(-20.0) + 요 게이트(10°) 신설
- 동체 기준 상대 좌표 및 스폰 오리진 좌표계 정렬로 보상 스케일 안정화
- 64 환경 스모크 테스트 통과 및 4,096 환경 Run 55 GPU 본 학습 착수

### [2026-09-14 — 4,096 환경 Run 54 완주(Iter 4099, Reward 40.31 신기록) 및 체크포인트 물리 전수 스윕·골든 모델 채택](journal/2026-09-14.md#0839--0845--4096-환경-run-54-완주iter-4099-reward-4031-신기록-및-체크포인트-물리-전수-스윕골든-모델-채택)
- 4,096 환경 Run 54 후반부 1,300 이터레이션 GPU 완주 (누적 4,099 iters 도달, 평균 보상 40.31 신기록)
- Iter 2800~4099 체크포인트 대상 물리 시뮬레이션(BAM m6 50Hz) 착지 및 기립 핸드오버 전수 스윕 평가 수행
- 골든 체크포인트 `model_2800` 확정 및 `policies/jump.onnx` 정식 승격 (도약고 152.1mm, Vz +0.769m/s, 착지 피치 1.8°, 롤 0.9°, 115.9mm 완벽 기립)
- 점프 추론 및 환경 구성 전체 8개 단위 테스트 100% 무결점 통과 검증
- D:\ 루트 잔류 임시 미디어 파일 6개 안전 정리 완료

### [2026-09-11 — 대화형 뷰어 점프 실행 시 전복 증상 재현 원인 정밀 격리 및 액추에이터 제어 지연(Latency) 영향 규명](journal/2026-09-11.md#1740--1755--대화형-뷰어-점프-실행-시-전복-증상-재현-원인-정밀-격리-및-액추에이터-제어-지연latency-영향-규명)
- 대화형 뷰어 점프 시 안면 전복(고꾸라짐) 증상 정밀 격리 테스트 수행
- 액추에이터 제어 지연 버퍼(`_jump_action_lag`) 미적용 시 도약 착지 단계에서 피치 $+83.0^\circ$로 100% 전복됨을 규명
- 접촉 마찰/초기 조건 144개 전수 탐색 결과 특정 고마찰($\mu \ge 1.5$) 및 지연 누락 조건에서 39건의 전복 발생 확인 및 세션 재시작/환경 격리 절차 확립

### [2026-09-11 — 대화형 시뮬레이터 착지 후 쏠림 및 고꾸라짐(전복) 결함 원인 규명 및 1.0s 완주 핸드오버 정상화](journal/2026-09-11.md#2026-09-11--대화형-시뮬레이터-착지-후-쏠림-및-고꾸라짐전복-결함-원인-규명-및-10s-완주-핸드오버-정상화)
- 뷰어 점프 시 도약 후 착지 직후 로봇이 한쪽으로 쏠리며 안면 전복(Pitch +53.7°, Roll +14.4°)되는 결함 100% 재현
- 원인 분석: 점프 정책 학습 사이클(1.0s, 50스텝) 대비 뷰어 `jump_duration`이 0.60s로 조기 차단되어 착지 충격 흡수 및 다리 모으기(`jump_landing_rest`) 도중 불완전한 상태에서 `standing`으로 강제 이양 + 뷰어 벽시계 시간 차감 불일치
- `jump_duration = 1.0s` 정상화 + 물리 제어 스텝(`control_dt=0.02s`) 동기화 + 핸드오버 액션 리셋으로 착지 후 롤 편향 $0.7^\circ$(95% 감소), 피치 $2.3^\circ$(96% 억제), 115.7mm 무흔들림 완벽 직립 안착 달성 (전복률 0%)

### [2026-09-11 — 대화형 시뮬레이터(`infer_policy.py`) 점프 미발동 결함 원인 규명 및 해결](journal/2026-09-11.md#2026-09-11--대화형-시뮬레이터infer_policypy-점프-미발동-결함-원인-규명-및-해결)
- 뷰어 기립 상태에서 점프 발동 시 $Z=116.4\text{mm}$에 갇혀 도약하지 못하는 결함 100% 재현
- 원인 분석: 기립 목 숙임(-0.12rad)이 점프 정책 정규화기 $-12\sigma$ OOD로 작용하여 신전 토크 85% 차단 + 잔여 last_action + 0지연 물리 불일치
- 머리 관측 중립화 + last_action 초기화 + 1스텝 제어 지연 유지로 $Z=151.9\text{mm}$ 폭발적 도약, $V_z=+0.66\text{m/s}$, 양발 체공 7.9cm/4.2cm, $116.1\text{mm}$ 기립 복귀 완벽 해결

### [2026-09-11 — 도약 및 비행 중 관상면 롤 편향(Roll Tilt 17.8°) 원천 제거 및 완벽한 수직 기립 가위 점프 달성 (Run 54)](journal/2026-09-11.md#2026-09-11--도약-및-비행-중-관상면-롤-편향roll-tilt-178-원천-제거-및-완벽한-수직-기립-가위-점프-달성-run-54-run54_coronal_upright_split)
- 직전 Run 53 도약 및 비행 중 우측 롤 편향(최대 $+17.8^\circ$, 정점 $+10.0^\circ$) 원인 진단
- `jump_roll_tilt_penalty`(-30.0) + $\text{std}=8^\circ$ 롤 게이트(도약/비행/스플릿 보상 곱연산) + 직립 보상 대폭 강화($4\to 15$)
- 최대 롤 편향 $17.8^\circ \to 4.8^\circ$(73% 급감), 정점 롤 편향 $-0.3^\circ$(완전 수평 비행), 도약 속도 $+0.769\text{ m/s}$, 양발 지상고 86mm/69mm, 착지 후 118.2mm 완벽 기립 (Run 54, `model_2800.pt`)

### [2026-09-11 — 진짜 양발 공중 가위치기 점프 완성 (Run 53)](journal/2026-09-11.md#1348--1515--run-53-양발-곱bilateral-product-보상-기반-진짜-양발-공중-가위치기-점프-완성)
- 요구사항 구체화(양발 완전 공중 분리, 대칭 전후 벌림, 까치발 창 형태 방지)
- 양발 곱(`front_reach * rear_reach`) 보상 및 발목 까치발 억제 게이트 신설
- 2,600 이터레이션 완주: 역대 최고 보상 33.31, 도약고 169.7mm, 양발 최저 지상고 143.0mm, 전후 분리 81.3mm (Run 53, `model_2599.pt`)

### [2026-09-11 — 뒷발 지면 끌림 결함 해결 및 양발 완전 공중 분리 가위치기 완성 (Run 52)](journal/2026-09-11.md#2026-09-11--뒷발-지면-끌림한-발-도약-결함-해결-및-양발-완전-공중-분리-가위치기-완성-run-52-run52_signed_stagger_split)
- 오른발 끌림 역학 규명(조기 이륙 비대칭 & 지면 피벗 편법)
- `foot_height_symmetry_penalty`(40.0) + `elevation_gate` + 연속 방향성 스플릿 그래디언트
- 왼발 59.2mm / 오른발 29.8mm(지면 끌림 0), Vz +0.609m/s, 착지 115.9mm 완벽 기립 (Run 52, `model_1100.pt`)

### [2026-09-11 — 머리 투석기 치팅(73° 꺾임/충돌) 박멸 및 Run 12 베이스 가위 점프 복원 (Run 49)](journal/2026-09-11.md#2026-09-11--머리-투석기-치팅73-꺾임충돌-박멸-및-run-12-베이스-가위-점프-복원-run-49-run12_split_jump)
- 독립 물리 평가기(`eval_jump_fitness.py`) 도입 및 과거 정책 결함(머리 73° 처박기) 규명
- Run 12(`model_349`) 기반 웜스타트 + `bad_head_pitch` 하드 킬 + 머리 억제 복원
- 머리 오차 7.2°(직립 유지), 머리 충돌 0회, Vz +0.588m/s, 착지 0.4° 기립 전 항목 합격 (Run 49, `model_750.pt`)

### [2026-09-11 — 모터 동역학 한계 규명 및 발레 그랑 주테(Grand Jeté) 스플릿 점프 완성 (Run 48)](journal/2026-09-11.md#2026-09-11--모터-동역학-한계-규명-및-발레-그랑-주테grand-jeté-스플릿-점프-완성-run-48)
- 7.4V XL330-M288-T 역기전력 및 도약 한계선($V_{z,\text{max}} \approx 0.65\text{ m/s}$) 심층 규명
- 공중 체공 게이트(`flight_gate`) 기반 지면 수직 도약 + 공중 그랑 주테 분리
- 실측 6.2cm 클리어런스, 착지 피치 $0.0^\circ$ 무반동 기립 복원, 보상 119.25 신기록 달성 (Run 48, `model_2400.pt`)

### [2026-09-11 — 가위치기(스플릿 점프) 착지로 전방 쏠림 완벽 극복 및 전후 지지면 4배 확장 (Run 47)](journal/2026-09-11.md#2026-09-11--가위치기스플릿-점프-착지로-전방-쏠림-완벽-극복-및-전후-지지면-4배-확장-run-47)
- 대칭 강제 오판 철폐 및 `ENABLE_SYMMETRY = False` 전환
- 동체 헤딩 투영 기반 `jump_scissor_split_reward` 신설 (Split 목표 60mm, weight 60.0)
- 실측 전후 지지면 95.7mm 확보, 접지 피치 $-0.9^\circ$ 완벽 직립 복원 (Run 47, `model_2050.pt`)

### [2026-09-11 — 앞발 뻗기·가위차기 치팅 원천 차단 및 안정적 착지 기립 복원 (Eureka Gen 10, Run 46)](journal/2026-09-11.md#2026-09-11--앞발-뻗기가위차기-치팅-원천-차단-및-안정적-착지-기립-복원-eureka-gen-10-run-46)
- 앞발 내밀기 치팅 원인 규명
- 승수형 결합(`height_score * (1.0 + 0.5 * clearance)`) 및 시상면 발 위치 페널티 신설
- `action_std` 폭발(30.8 $\rightarrow$ 1.48) 완전 억제 및 대칭 기립 복원 (Run 46)

### [2026-09-10 — Eureka Gen 6~9: 스쿼트 심화 + 독립 Tuck 보상 분리 (Run 42~45)](journal/2026-09-10.md)
- Run 41(6.7cm) 베이스라인에서 10cm+ 목표로 풀 파라미터 패키지 적용 (Gen 6)
- 스모크 테스트에서 `min_knee_flexion=1.05` 초기 gate 막힘 발견 → 0.90으로 완화
- 곱셈 붕괴(height_score≈0 → tuck gradient 소멸) 원인 규명 및 `jump_aerial_tuck_reward` 독립 함수 분리 (Gen 7)
- Gen 8(합산 구조) 및 Gen 9(Running-max 절대 높이) 최적화로 지표상 신기록 달성

### [2026-09-09 — 점프 지속시간 버그 해결, Eureka 진화 & 최고 고도(6.7cm) 달성 (Run 22~41)](journal/2026-09-09.md)
- Run 22 평가 및 `policies/jump.onnx` 배포 완료: 완전 좌우 대칭 무릎 턱 및 단 1회 CMJ 도약 확립
- Run 24 치팅 보상 완전 제거 및 실측 39.8mm(4cm) 체공 점프 달성
- 깊은 풀 스쿼트(Z=64mm) 하드 크라우치 게이트 및 폭발적 도약 달성 (Run 26)
- 점프 지속시간(jump_duration) 1.0s 경계 전복 버그 규명 및 0.48s 전환 정상화
- Eureka 기법 기반 점프 보상 함수 반복 최적화 (Gen 1~5)
- 대칭성 과도 규제로 인한 점프 높이 회귀(5.4→3.2cm) 원인 규명 및 Height-First 보상 전면 복원 (Run 41, 6.7cm 달성)

### [2026-09-08 — Windows 환경 구축 & 점프(CMJ) 기초 (Run 1~21)](journal/2026-09-08.md)
- Windows 환경 시뮬레이터(`infer_policy.py`) 키보드 제어 지원 및 실행 환경 구축
- RTX 5060 GPU 가속 PyTorch(cu128) 환경 구축 및 강화학습 스모크 테스트 성공
- 점프(Jump) 에피소딕 정책 구현 및 RTX 5060 4096-env GPU 학습
- 5단계 카운터무브먼트 점프(CMJ) 프레임워크 수립 (웅크림, 도약, 체공, 착지 완충, 기립 복귀)
- 개구리 다리 찢기(Frog Split) 및 바닥 체류(Camping) 완전 박멸
- 280g 대형 머리 처박힘(Head Droop) 회전 모멘트 규명 및 `head_neutral` 억제
- Run 12 완료: 2회 연속 점프 근절, 발 앞 뻗음 72% 억제, 단 1회의 깔끔한 CMJ 도약 확립
- Run 14~21: 탐색 절벽 극복, 공중 무릎 접기(Knee Tuck) 좌우 대칭화 및 추진-턱 물리 정합

### [2026-09-07 — 맥미니 시뮬레이터 및 CPU 분산 학습](journal/2026-09-07.md)
- 맥미니(M4)에서 시뮬레이터 구동 및 CPU 분산 학습 환경 검증
- PyTorch MPS 미지원 확인 및 CPU 분산 학습 실험
- Ray 분산 학습 스케일링 결과 (2/4/6/8/10 워커 벤치마크)
- MJCF 씬 로딩 및 duck-body 시뮬레이터 검증
