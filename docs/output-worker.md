# Optional CPU output worker

Stacked on device workers (#9) and prepared prefetch (#7).
`screen --output-worker` moves owned prepared molecular data and completed
search results into a bounded CPU writer. Only grid dimensions are copied;
no CUDA context, grid or device workspace is transferred. The owner may
continue preparing/searching while output is produced. Output credits and
host admission count remain held until matching write acknowledgement;
the batch manifest requires all writes to be acknowledged. A slow writer
blocks admission or submission rather than being treated as a scheduler stall.
Fatal worker failures withhold the batch completion marker and join workers.

The job channel has one waiting slot plus one active writer; acknowledgement
count is bounded by admitted tasks. One optional writer per device is an
initial implementation, not a shared I/O pool. This does not create true
asynchronous CUDA transfer or cross-ligand kernels. Compare serial versus
prefetch+writer wall time and output fidelity. No measured speedup or GPU
validation is claimed.
