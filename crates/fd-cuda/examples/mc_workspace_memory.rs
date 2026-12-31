//! Offline allocation requests for a single MC workspace at bucket capacity.
//! cargo run -p fd-cuda --example mc_workspace_memory -- 7 64 8 42 96

use fd_cuda::GpuMcWorkspace;

fn main() -> Result<(), String> {
    let counts = std::env::args()
        .skip(1)
        .map(|arg| {
            arg.parse::<usize>()
                .map_err(|_| format!("invalid count: {arg}"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let [chains, atoms, torsions, moving, pairs] = counts.as_slice() else {
        return Err("usage: mc_workspace_memory CHAINS ATOMS TORSIONS MOVING PAIRS".into());
    };
    let capacity = [*atoms, *torsions, *moving, *pairs];
    println!("Requested bytes for {chains} chains, capacity {capacity:?}");
    for (mode, memory) in [
        (
            "ordinary",
            GpuMcWorkspace::estimate_workspace_memory(*chains, capacity),
        ),
        (
            "ordered",
            GpuMcWorkspace::estimate_ordered_workspace_memory(*chains, capacity),
        ),
        (
            "staged OPT00",
            GpuMcWorkspace::estimate_staged_opt00_memory(*chains, capacity),
        ),
    ] {
        let memory = memory.ok_or_else(|| format!("{mode} capacity is invalid or overflows"))?;
        println!("{mode} {memory:#?}");
    }
    Ok(())
}
