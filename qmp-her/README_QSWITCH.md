# QMP-HER Sederhana

Folder ini berisi implementasi QMP-HER untuk tugas grasp lalu place/insert.
Ide intinya sederhana: pada setiap step, beberapa policy memberi kandidat aksi
6-DoF, lalu critic SAC memilih kandidat dengan nilai `Q(s, a)` tertinggi.

## Bagaimana Kode ini bekerja

1. Environment memberikan state saat ini dalam format HER:
   `observation`, `achieved_goal`, dan `desired_goal`.
2. `QSwitchSAC` meminta kandidat aksi dari tiga sumber:
   `primitive_grasp`, `primitive_insert`, dan actor SAC target.
3. Semua kandidat aksi dimasukkan ke critic SAC sebagai pasangan state-action
   `Q(s, a)`.
4. Kandidat dengan Q terbesar dieksekusi di environment.
5. Transisi disimpan ke `HerReplayBuffer`, lalu HER merelabel goal agar sample
   gagal tetap bisa menjadi pengalaman belajar.

Tidak ada aturan tambahan untuk memilih kandidat. Semua kandidat boleh ikut
dibandingkan; keputusan akhir ada di critic.

## File Penting

- `train_qswitch.py`
  Entry point training. Di sini env, primitive, replay buffer HER, dan model
  `QSwitchSAC` dibuat.
- `evaluate_qswitch.py`
  Entry point evaluasi. Mode `qswitch` memakai selector kandidat yang sama
  dengan training.
- `qmpher/q_switch_sac.py`
  Inti QMP-HER. File ini mengumpulkan kandidat aksi, menghitung Q value, lalu
  memilih aksi terbaik.
- `qmpher/primitives.py`
  Adapter primitive. File ini membuat kandidat aksi dari model grasp dan insert
  yang sudah dilatih.
- `qmpher/sync.py`
  Menyalin state live QMP env ke hidden env primitive agar primitive mendapat
  observation yang sesuai dengan env asal training-nya.
- `qmpher/envs.py`
  Environment QMP mandiri. File ini membuat observation HER, reward, reset,
  step, dan kontrol gripper otomatis.
- `qmpher/callbacks.py`
  Logging ringkas keputusan QMP-HER ke terminal/TensorBoard.

## Alur Training Dari `main()`

Alur dimulai di `train_qswitch.py`.

Fungsi yang perlu disebut:

- `main()`
- `build_env(args, videos_dir, run_name)`
- `build_primitives(args)`
- `build_qswitch_config(args)`
- `QSwitchSAC(..., replay_buffer_class=HerReplayBuffer, ...)`
- `model.learn(...)`

Potongan penting:

```python
env = build_env(args, videos_dir, run_name)
primitive_ensemble = build_primitives(args)
qswitch_config = build_qswitch_config(args)

model = QSwitchSAC(
    "MultiInputPolicy",
    env,
    primitive_ensemble=primitive_ensemble,
    qswitch_config=qswitch_config,
    replay_buffer_class=HerReplayBuffer,
    replay_buffer_kwargs={
        "n_sampled_goal": args.n_sampled_goal,
        "goal_selection_strategy": args.goal_selection_strategy,
    },
)
```

Maknanya:

- `MultiInputPolicy` dipakai karena observation berupa dict.
- `HerReplayBuffer` dipakai agar goal bisa direlabel.
- `primitive_ensemble` berisi primitive grasp dan insert.
- `qswitch_config` berisi konfigurasi selector sederhana.

## Alur Setiap Step Rollout

Saat `model.learn(...)` berjalan, Stable-Baselines3 memanggil
`QSwitchSAC._sample_action(...)`.

Fungsi utama:

- `QSwitchSAC._sample_action(...)`
- `QSwitchSAC.qswitch_action(...)`
- `QSwitchSAC._collect_candidates(...)`
- `QSwitchSAC._candidate_q_values(...)`

Ringkasnya:

```python
def _sample_action(self, learning_starts, action_noise=None, n_envs=1):
    parent_action, parent_buffer_action = super()._sample_action(...)

    obs = self._extract_single_obs(self._last_obs)
    target_env = first_env_from_vec(self.env)

    return self.qswitch_action(
        obs=obs,
        parent_action=parent_action,
        target_env=target_env,
    )
```

Maknanya:

- `super()._sample_action(...)` menghasilkan aksi actor SAC target.
- Aksi target itu tidak langsung dieksekusi.
- Aksi target hanya menjadi salah satu kandidat yang akan dibandingkan dengan
  primitive.

## Cara Kandidat Aksi Dikumpulkan

Bagian ini ada di `QSwitchSAC._collect_candidates(...)`.

```python
primitive_candidates = self.primitive_ensemble.candidate_actions(
    current_obs=primitive_obs,
    target_env=target_env,
    expected_action_shape=action_shape,
)

candidates = list(primitive_candidates)
candidates.append(
    PrimitiveCandidate(
        label="target_policy",
        action=np.asarray(parent_action[0], dtype=np.float32).reshape(-1),
        source="target_policy",
    )
)
```

Maknanya:

- `primitive_ensemble.candidate_actions(...)` mengambil kandidat dari primitive.
- Setelah itu actor SAC target ditambahkan sebagai kandidat.
- Jadi daftar kandidat minimal berisi:
  `primitive_grasp`, `primitive_insert`, dan `target_policy`.
- Jika `--include-zero-action` dipakai, `zero_action` ikut ditambahkan hanya
  untuk debug.

## Dari Mana Primitive Berasal?

Primitive dibuat di `build_primitives(args)`.

```python
return PrimitiveEnsemble(
    [
        GraspPrimitiveAdapter(..., label="primitive_grasp"),
        InsertPrimitiveAdapter(..., label="primitive_insert"),
    ]
)
```

### Primitive Grasp

Fungsi penting:

- `GraspPrimitiveAdapter.candidate_actions(...)`
- `sync_grasp_env_from_target(...)`

Potongan:

```python
sync_grasp_env_from_target(
    target_env=unwrap_env(target_env),
    grasp_env=grasp_env,
    target_object_name="box",
)
obs = grasp_env._get_obs()
action, _ = model.predict(obs, deterministic=self.deterministic)
```

Maknanya:

- Model grasp dilatih di env grasp asalnya.
- Agar observation cocok, state QMP live disalin dulu ke hidden `GraspingEnvIK`.
- Setelah itu model grasp memprediksi satu aksi 6-DoF.

### Primitive Insert

Fungsi penting:

- `InsertPrimitiveAdapter.candidate_actions(...)`
- `sync_insert_env_from_target(...)`

Potongan:

```python
sync_insert_env_from_target(
    target_env=env,
    insert_env=insert_env,
    target_object_name="box",
)
obs = insert_env._get_obs()
action, _ = model.predict(obs, deterministic=self.deterministic)
```

Maknanya:

- Model insert juga tetap memakai env asalnya.
- State QMP live disalin ke hidden `InsertTargetEnvIK`.
- Model insert memberi satu kandidat aksi 6-DoF.
- Kandidat insert selalu diberikan ke selector; critic yang menentukan apakah
  aksi ini layak dipilih.

## Cara Critic Memilih Aksi

Pemilihan aksi terjadi di `QSwitchSAC.qswitch_action(...)`.

```python
q_values = self._candidate_q_values(obs=obs, candidate_actions=actions)
finite_q = np.isfinite(q_values)
selected_index = int(np.argmax(np.where(finite_q, q_values, -np.inf)))

selected_action = actions[selected_index].reshape(1, -1)
selected_buffer_action = self.policy.scale_action(selected_action)
```

Maknanya:

- Semua kandidat aksi disusun menjadi array `actions`.
- Critic menghitung nilai Q untuk setiap kandidat.
- `argmax` memilih kandidat dengan Q tertinggi.
- `selected_action` dieksekusi di environment.
- `selected_buffer_action` adalah versi action yang sudah diskalakan untuk SAC.

## Cara Q Value Dihitung

Perhitungan Q ada di `QSwitchSAC._candidate_q_values(...)`.

```python
obs_batch = self._repeat_obs_for_candidates(obs, candidate_actions.shape[0])
scaled_actions = self.policy.scale_action(candidate_actions)

obs_tensor = obs_as_tensor(obs_batch, self.device)
action_tensor = th.as_tensor(scaled_actions, device=self.device).float()

q_values = critic(obs_tensor, action_tensor)
q_stack = th.cat([q.reshape(-1, 1) for q in q_values], dim=1)
selected_q = q_stack.min(dim=1).values
```

Maknanya:

- State `s` sama untuk semua kandidat.
- Yang berbeda hanya action `a`.
- Critic menghitung `Q(s, a)` untuk setiap action.
- SAC punya twin critic, jadi default-nya memakai nilai minimum agar konservatif.
- Opsi `--q-aggregation` bisa memilih `min`, `mean`, atau `q1`.

## Peran HER

HER ada di level replay buffer, bukan di selector kandidat.

Di `train_qswitch.py`:

```python
replay_buffer_class=HerReplayBuffer
replay_buffer_kwargs={
    "n_sampled_goal": args.n_sampled_goal,
    "goal_selection_strategy": args.goal_selection_strategy,
}
```

Di `QMPGraspInsertEnv._get_obs()`:

```python
return {
    "observation": self._get_flat_obs(),
    "achieved_goal": self._get_achieved_goal(),
    "desired_goal": self._get_desired_goal(),
}
```

Maknanya:

- `achieved_goal` adalah pose objek saat ini.
- `desired_goal` adalah pose target.
- Jika episode gagal mencapai target asli, HER bisa mengganti target dengan goal
  yang benar-benar tercapai, sehingga data gagal tetap berguna untuk training.

## Peran Environment

Environment utama ada di `QMPGraspInsertEnv`.

Fungsi penting:

- `reset_model()`
- `step(action)`
- `_get_obs()`
- `compute_reward(...)`
- `_get_rew(...)`

Di `step(action)`, action yang sudah dipilih selector masuk ke IK:

```python
action, target_ctrl, _ik_result = self._ik_action_to_target_ctrl(action)
self._apply_manual_gripper_to_ctrl(target_ctrl)
self.do_simulation(...)
reward, reward_info = self._get_rew(metrics)
```

Maknanya:

- Policy hanya memilih gerak Cartesian 6-DoF.
- IK mengubah action menjadi target joint control.
- Gripper tetap otomatis berdasarkan kondisi environment.
- Reward dan info dikembalikan untuk SAC dan logging.

## Evaluasi

Evaluasi QMP-HER memakai jalur selector yang sama.

Fungsi penting di `evaluate_qswitch.py`:

- `build_eval_qswitch_config(args)`
- `action_from_qswitch(...)`
- `run_task_episodes(...)`

Potongan:

```python
selected_action, _buffer_action = model.qswitch_action(
    obs=single_obs,
    parent_action=target_action,
    target_env=target_env,
)
```

Maknanya:

- Evaluasi mode `qswitch` tetap mengumpulkan kandidat primitive dan target.
- Pemilihan tetap memakai critic.
- Mode `target` hanya menjalankan actor SAC target tanpa primitive selector.

## Kalimat Siap Pakai Saat Ditanya

> QMP-HER saya tidak memilih primitive dengan aturan manual. Pada setiap step,
> primitive grasp, primitive insert, dan actor SAC target semuanya memberi
> kandidat action. Lalu critic SAC menghitung `Q(s, a)` untuk setiap kandidat.
> Action dengan Q tertinggi dieksekusi. HER bekerja di replay buffer dengan
> `achieved_goal` dan `desired_goal`, sehingga pengalaman yang gagal tetap bisa
> dipakai untuk belajar.

## Contoh Training

```bash
python qmp-her/train_qswitch.py \
  --grasp-model melogs/ik_models/grasp-ik-model.zip \
  --insert-model melogs/ik_models/insert-ik-model.zip \
  --total-timesteps 1000000
```

Video rollout direkam ke `qmp-her/runs/<run-name>/videos`. Pakai
`--video-freq 0` untuk mematikan recording.

## Contoh Evaluasi

```bash
python qmp-her/evaluate_qswitch.py
```

Skrip evaluasi otomatis mengambil checkpoint `.zip` terbaru di
`qmp-her/runs/**/models/`. Untuk menjalankan actor SAC target tanpa primitive
selector:

```bash
python qmp-her/evaluate_qswitch.py --mode target
```
