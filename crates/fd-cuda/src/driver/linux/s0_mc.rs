//! Single-context direct S0 Monte Carlo followed by ordered device bank selection.

use super::*;
use crate::ferrum_mc::{
    abi::{BankReceipt, Receipt, Settings, NO_ROW, SEARCH_THREADS},
    PreparedResidentS0Mc, ResidentS0McReadback, ResidentS0McTiming,
};
use std::time::Instant;

impl private::Sealed for Settings {}
impl CudaValue for Settings {}
impl private::Sealed for Receipt {}
impl CudaValue for Receipt {}
impl private::Sealed for BankReceipt {}
impl CudaValue for BankReceipt {}
impl private::Sealed for [u32; 2] {}
impl CudaValue for [u32; 2] {}
impl private::Sealed for [f64; 3] {}
impl CudaValue for [f64; 3] {}

const BAD_SPAN: CudaError = CudaError::InvalidInput("resident S0 MC span exceeds the launch ABI");

fn argument<T: CudaValue>(buffer: &CudaBuffer<T>) -> Result<CheckedKernelArgument<'_>, CudaError> {
    buffer.checked_kernel_argument(u32::try_from(buffer.len()).map_err(|_| BAD_SPAN)?)
}

fn input<T: CudaValue + Default>(
    context: &Arc<CudaContext>,
    values: &[T],
) -> Result<CudaBuffer<T>, CudaError> {
    u32::try_from(values.len()).map_err(|_| BAD_SPAN)?;
    if values.is_empty() {
        return CudaBuffer::from_slice(context, &[T::default()]);
    }
    CudaBuffer::from_slice(context, values)
}

fn filled<T: Copy>(n: usize, value: T) -> Result<Vec<T>, CudaError> {
    let mut entries = Vec::new();
    entries
        .try_reserve_exact(n)
        .map_err(|_| CudaError::InvalidInput("resident S0 MC host allocation failed"))?;
    entries.resize(n, value);
    Ok(entries)
}

// Initializing the device arenas also initializes references to typed scratch
// formed by the kernels. Limit transient pageable staging memory per buffer.
fn scratch<T: CudaValue + Default>(
    context: &Arc<CudaContext>,
    count: usize,
) -> Result<CudaBuffer<T>, CudaError> {
    let count = count.max(1);
    u32::try_from(count).map_err(|_| BAD_SPAN)?;
    let buffer = CudaBuffer::alloc(context.clone(), count)?;
    let chunk_len = count.min((1024 * 1024 / mem::size_of::<T>()).max(1));
    let chunk = filled(chunk_len, T::default())?;
    for offset in (0..count).step_by(chunk_len) {
        buffer.copy_from_slice_at(offset, &chunk[..chunk_len.min(count - offset)])?;
    }
    Ok(buffer)
}

pub(crate) fn run_s0_mc(
    session: &crate::CudaSession,
    prepared: &PreparedResidentS0Mc<'_>,
) -> Result<ResidentS0McReadback, CudaError> {
    let context = &session.context;
    let search = context.function("fd_ferrum_s0_mc_search_f32")?;
    let bank = context.function("fd_ferrum_s0_mc_bank_f64")?;
    context
        .launch_limits
        .check(prepared.settings.chains, 1, SEARCH_THREADS, 0)?;
    if context.memory_info()?.free_bytes < prepared.device_bytes {
        return Err(CudaError::LaunchLimit(
            "resident S0 MC workspace exceeds available VRAM",
        ));
    }
    let stream = CudaStream::create(context.clone())?;
    let start = CudaEvent::create(context.clone())?;
    let search_end = CudaEvent::create(context.clone())?;
    let bank_end = CudaEvent::create(context.clone())?;
    let layout = prepared.layout;
    let p = &prepared.packed;
    let mut raw = ResidentS0McReadback {
        receipts: filled(layout.rows, Receipt::default())?,
        torsions: filled(layout.emitted_torsions, 0.0)?,
        ids: filled(layout.rows, NO_ROW)?,
        selected: filled(prepared.settings.modes as usize, NO_ROW)?,
        bank: BankReceipt {
            status: u32::MAX,
            length: 0,
            best: NO_ROW,
        },
        timing: ResidentS0McTiming::default(),
    };

    let uploading = Instant::now();
    let settings = input(context, &[prepared.settings])?;
    let options = input(context, &[p.config])?;
    let receptor = input(context, &p.batch.receptor)?;
    let receptor_xyz = input(context, &prepared.receptor_world)?;
    let ligand = input(context, &p.batch.ligand)?;
    let heavy = input(context, &p.heavy)?;
    let offsets = input(context, &p.batch.offsets)?;
    let neighbors = input(context, &p.batch.edges)?;
    let atoms = input(context, &p.atoms)?;
    let joints = input(context, &p.joints)?;
    let moving = input(context, &p.moving)?;
    let reference = input(context, &prepared.reference_world)?;
    let axes = input(context, &prepared.axes)?;
    let enclosing = input(context, prepared.enclosing)?;
    let owners = input(context, prepared.owners)?;
    let search_scratch = scratch::<u64>(context, layout.search_words)?;
    let bank_scratch = scratch::<u64>(context, layout.bank_words)?;
    let receipts = input(context, &raw.receipts)?;
    let torsions = input(context, &raw.torsions)?;
    let heavy_xyz = scratch::<[f64; 3]>(context, layout.emitted_coords)?;
    let ids = input(context, &raw.ids)?;
    let selected = input(context, &raw.selected)?;
    let bank_result = input(context, &[raw.bank])?;
    raw.timing.upload_ms = uploading.elapsed().as_secs_f64() * 1000.0;

    let search_args = [
        argument(&settings)?,
        argument(&options)?,
        argument(&receptor)?,
        argument(&receptor_xyz)?,
        argument(&ligand)?,
        argument(&heavy)?,
        argument(&offsets)?,
        argument(&neighbors)?,
        argument(&atoms)?,
        argument(&joints)?,
        argument(&moving)?,
        argument(&reference)?,
        argument(&axes)?,
        argument(&enclosing)?,
        argument(&owners)?,
        argument(&search_scratch)?,
        argument(&receipts)?,
        argument(&torsions)?,
        argument(&heavy_xyz)?,
    ];
    let bank_args = [
        argument(&settings)?,
        argument(&receipts)?,
        argument(&heavy_xyz)?,
        argument(&bank_scratch)?,
        argument(&ids)?,
        argument(&selected)?,
        argument(&bank_result)?,
    ];
    start.record(&stream)?;
    search.launch_checked_population::<19, false>(
        &stream,
        search_args,
        15..19,
        &mut [std::ptr::null_mut(); 19],
        (prepared.settings.chains, SEARCH_THREADS),
        "cuLaunchKernel(direct S0 MC search)",
    )?;
    search_end.record(&stream)?;
    bank.launch_checked_population::<7, false>(
        &stream,
        bank_args,
        3..7,
        &mut [std::ptr::null_mut(); 7],
        (1, 1),
        "cuLaunchKernel(direct S0 MC bank)",
    )?;
    bank_end.record(&stream)?;
    bank_end.synchronize()?;
    raw.timing.search_kernel_ms = f64::from(start.elapsed_ms(&search_end)?);
    raw.timing.bank_kernel_ms = f64::from(search_end.elapsed_ms(&bank_end)?);

    let downloading = Instant::now();
    receipts.copy_to_slice(&mut raw.receipts)?;
    if !raw.torsions.is_empty() {
        torsions.copy_to_slice(&mut raw.torsions)?;
    }
    ids.copy_to_slice(&mut raw.ids)?;
    selected.copy_to_slice(&mut raw.selected)?;
    bank_result.copy_to_slice(std::slice::from_mut(&mut raw.bank))?;
    raw.timing.download_ms = downloading.elapsed().as_secs_f64() * 1000.0;
    Ok(raw)
}
