# RTX 4090 GPU multiprocessing evaluation timing

This task remeasures evaluation runtime only. It does not train models or replace the paper's performance results. Existing CPU timing outputs and manuscript documents remain unchanged.

- One existing model and one evaluation run per grid/algorithm, with a fixed evaluation seed and a global interaction limit of 2,446. Beam width remains 1,200.
- Neural computation uses the rented NVIDIA RTX 4090. Physical environment calculations use eight separate CPU processes with one calculation thread per process. Algorithms run sequentially.
- Sampling uses eight independent trajectories; the shared policy is evaluated centrally on the GPU. Beam search retains the original ranking and pruning and evaluates selected physical transitions in parallel.
- GRNN retains its native sequential search and online update order. It uses the GPU but is not converted to multiprocessing.
- Elapsed time measures the evaluation call, with CUDA synchronization at both ends. It includes interprocess communication, and excludes model loading, worker/environment startup, and final output writing. Native GRNN online updates remain inside its evaluation call.
- PF, OPF, and interaction counts aggregate actual work. Neural forward calls count actual invocations; one batched forward pass counts as one call. Initialization work is recorded separately and excluded.
- Parallel sampling and GPU arithmetic can change sampled trajectories. These timings describe the implemented parallel evaluation protocol; they must not be presented as a rerun of the paper's multi-seed performance statistics or as strict paired CPU/GPU speedup estimates.
- AC initialization data are restored independently for each checkpoint family. Matrix hashes must match the trained environment. Original physical-source checks remain enabled. No hash bypass is used.

Qualification: 17 checks passed, including serial-versus-parallel beam comparisons on DC39 and AC39 with 47 interactions. Completed paths and losses matched exactly in these checks. Qualification is bounded evidence, not proof of equivalence for every sampled trajectory.

Final artifacts: 50 real timing rows, raw results and hashes on F:, and one new Word document in the requested manuscript analysis folder. No incomplete or estimated timing rows may be delivered as measured results.
