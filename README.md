# Gaussian process model predictive control of a Furuta pendulum

**Taha Souhail Haddaoui** · Control engineering · MATLAB and Simulink

I implemented a Gaussian process model predictive controller in MATLAB and built a separate nonlinear plant in Simulink. A single motor must move the rotary arm along a reference while keeping the pendulum balanced. I investigated how the choice of training target and the conversion from acceleration to motor voltage affect tracking. In the first implementation, every command reached the ±5 V limit. In the revised implementation, the largest command magnitude on the same composite reference was **3.724 V**.

[Revised controller](matlab/furuta_gpmpc_quanser_ubar_patch.m) · [Original controller](matlab/furuta_gpmpc_quanser_full.m) · [Simulation records](results/) · [Simulink plant](simulink/furuta_plant_block.slx)

![Original MATLAB plots for the revised composite run showing arm and pole tracking, errors, motor voltage and the MPC solution](figures/Fig6_style_single_composite_ubar.png)

*Revised controller, composite reference. The top left panel compares the simulated arm angle in blue with the requested angle in dashed red. The lower middle panel shows the applied motor voltage.*

## How the Furuta pendulum works

<img width="450" height="450" alt="furuta" src="https://github.com/user-attachments/assets/e345e645-350f-49c6-85bb-df0ce26ffd4d" />


## Dynamics of the Furuta pendulum

<img width="500" height="305" alt="Furuta_pendulum" src="https://github.com/user-attachments/assets/bb624068-69db-4a29-93c5-001f347cb478" />


## What changed in the model

The first implementation forms a learning target by subtracting pole angular acceleration from motor voltage. The quantities have different units. The revision multiplies voltage by the state-dependent motor gain, so the input term has units of angular acceleration. It also changes the last feature of the Gaussian process for the rotary arm.

At each control step the revised controller converts its internal command back to voltage before applying the motor limit. The change affects both training and control. The archived comparison cannot tell us how much each individual change contributed.

| Where to look | Direct voltage | Gain-scaled input |
|---|---|---|
| Training features and targets | [Data collection](matlab/furuta_gpmpc_quanser_full.m#L278-L283) | [Input transformation](matlab/furuta_gpmpc_quanser_ubar_patch.m#L240-L253) |
| Control update | [Voltage and state update](matlab/furuta_gpmpc_quanser_full.m#L686-L696) | [Conversion back to volts](matlab/furuta_gpmpc_quanser_ubar_patch.m#L612-L627) |
| Prediction objective | [Original MPC cost](matlab/furuta_gpmpc_quanser_full.m#L717) | [Revised MPC cost](matlab/furuta_gpmpc_quanser_ubar_patch.m#L648) |

The [motor gain](matlab/furuta_gpmpc_quanser_ubar_patch.m#L284-L294) follows from the coupled inertia matrix. The [plant update](matlab/furuta_gpmpc_quanser_ubar_patch.m#L854-L889) computes the motor torque, solves for the two angular accelerations and updates the state.

## Saved simulation results

Each row covers eight seconds, 401 states and 400 motor commands. The control interval is 20 ms. Both saved configurations use the same initial state, plant parameters and arm reference for a given task.

| Arm reference | Input model | Arm RMSE (rad) | Pole RMSE (rad) | Commands at ±5 V |
|---|---|---:|---:|---:|
| Composite | [Direct](figures/Fig6_style_single_composite.png) | 21.5776 | 2.9065 | 400 / 400 |
| Composite | [Gain-scaled](figures/Fig6_style_single_composite_ubar.png) | **0.1753** | **0.1638** | **0 / 400** |
| Square | [Direct](figures/Fig6_style_single_square.png) | 20.3419 | 2.9588 | 400 / 400 |
| Square | [Gain-scaled](figures/Fig6_style_single_square_ubar.png) | **0.2380** | **0.1789** | **0 / 400** |

Arm root mean square error counts complete revolutions. Pole error is the wrapped difference from each controller’s own time-varying pole target. The arm reference is shared, while the pole targets can differ. The comparisons describe these simulations only.

<details>
<summary><strong>Inspect the saturation failure in the original composite run</strong></summary>

![Original MATLAB figure showing arm drift, a large pole deviation and voltage at the motor limits](figures/Fig6_style_single_composite.png)

The arm reaches roughly 36 radians. Compare the vertical scales before comparing the two sets of panels. The motor alternates between its voltage limits.

</details>

## Inspect or rerun

1. **Inspect the recorded runs.** Open the [direct-voltage MAT file](results/furuta_gpmpc_quanser_full_results.mat) or the [gain-scaled MAT file](results/furuta_gpmpc_quanser_ubar_patch_results.mat) in MATLAB. In `singleComposite` and `singleSquare`, inspect `t`, `x`, `ref.theta_d`, `alpha_d`, `e_theta` and `e_alpha`. The voltage field is `u` in the first implementation and `Vm` in the revision.
2. **Run a controller.** Open a fresh MATLAB session with Optimization Toolbox available. Work from a disposable copy of [matlab](matlab/) and run either script in the editor. The scripts clear workspace variables, close figures and save files with fixed names. The revision calls `fminunc` and `fmincon`. Both scripts set the seed to 42 and enable the fast configuration by default.
3. **Inspect repeatability.** Compare the [original](figures/Fig7_style_multi_runs.png) and [revised](figures/Fig7_style_multi_runs_ubar.png) repeat plots. The three repeats within each condition have identical error histories. They establish deterministic repeatability only.

### Separate Simulink plant

The [plant model](simulink/furuta_plant_block.slx) is a separate dynamics exercise saved in Simulink R2024a. The two controller scripts above integrate their own plant. Their figures do not come from this block.

The [parameter function](simulink/furuta_params_paper.m), [continuous dynamics](simulink/furuta_dynamics_appendixIIA.m), [model builder](simulink/build_furuta_plant_model.m) and [test function](simulink/test_furuta_plant_model.m) are included. The builder requires the base-workspace variable `p_furuta`. Its header gives the original setup instructions. Check the test output for a warning if the Simulink version falls back to zero input.

## Related studies

- [System identification and RST control](https://github.com/tahahdsouhail/furuta-system-identification) explores an alternative local model using a MuJoCo log and a pole-placement design.
- [GP control in Python](https://github.com/tahahdsouhail/furuta-mujoco-gpmpc) compares the optimiser’s runtime with the control deadline.
- [Paper relation map](https://github.com/tahahdsouhail/knowledge-graph-extraction/blob/main/figures/control-communities.png) shows how I organised the mathematical argument behind the reference method.

## Project context

I implemented predictive control, checked stability conditions and ran simulations for a course reproduction at USTO-MB. The underlying method is from Chen, Yi and Song, [Gaussian-Process-Based Control of Underactuated Balance Robots With Guaranteed Performance](https://doi.org/10.1109/TRO.2022.3203625), *IEEE Transactions on Robotics*, 2023. The reported values describe the local implementation. Hardware performance and a general stability guarantee were outside this comparison.
