"""Prepare an external Vina 1.2.7 C++ diagnostic, not a stock Vina binary.

Only use on verified upstream sources. A zero step override leaves the full
heuristic intact. A positive override changes global proposals per chain, not
local search, merge or refinement. Never link these files into FerrumDock.
"""
import argparse
import hashlib
from pathlib import Path
import shutil


DIGEST = {
    'vina.cpp': 'b4cab7558a50766339aece80e5522ff91ecadc376847517d748f9dcdfb3aabf0',
    'vina.h': '8ec33a87203da3c68ec25014eb4fffdf4368eb3a4baba4283aa57c86f1df364a',
    'monte_carlo.cpp': '93b139c946699252abe150533918601286b1688b76790241b6b143f74e4bc25b',
}

MAIN = r'''#include "vina.h"
#include <atomic>
#include <chrono>
#include <iostream>
std::atomic<unsigned long long> observed_calls{0};
unsigned requested_steps = 0;
int main(int argc, char **v) {
    // folder, center xyz, size xyz, first seed, seed count, chains, steps, cpu
    if (argc != 13) return 2;
    using clock = std::chrono::steady_clock;
    using seconds = std::chrono::duration<double>;
    const auto start = clock::now();
    const std::string dir(v[1]);
    const int seed = std::stoi(v[8]), count = std::stoi(v[9]);
    const int chains = std::stoi(v[10]), cpu = std::stoi(v[12]);
    requested_steps = std::stoul(v[11]);
    if (count < 1 || count > 128 || seed < 1 || seed > INT_MAX - (count-1)
        || cpu < 1 || cpu > 64 || chains < 1 || chains > 128) return 2;
    Vina engine("vina",cpu,seed,0);
    engine.set_receptor(dir+"/receptor.pdbqt");
    engine.set_ligand_from_file(dir+"/ligand.pdbqt");
    engine.compute_vina_maps(std::stod(v[2]),std::stod(v[3]),std::stod(v[4]),
                             std::stod(v[5]),std::stod(v[6]),std::stod(v[7]),0.375,false);
    const auto initial = engine.initial_model();
    const auto ready = clock::now();
    for(int i=0; i<count; ++i) {
        if(i) engine.restart(initial,seed+i);
        observed_calls = 0;
        engine.global_search(chains,9,1.,0);
        std::cout << "seed=" << seed+i << " calls=" << observed_calls.load() << '\n'
                  << engine.get_poses(9,100.) << '\n';
    }
    std::cerr << "timing setup_s=" << seconds(ready-start).count()
              << " dock_and_output_s=" << seconds(clock::now()-ready).count() << '\n';
}
'''


def prepare(src, dest):
    for name, digest in DIGEST.items():
        if hashlib.sha256((src / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'not pinned Vina 1.2.7: {name}')
    dest.mkdir()
    for p in src.iterdir():
        if p.suffix not in ('.h', '.cpp'):
            continue
        if p.name not in DIGEST:
            shutil.copyfile(p, dest / p.name)
            continue
        text = p.read_text()
        marker, extra = {
            'vina.h': ('int seed() { return m_seed; }', '''
    model initial_model() const { return m_model; }
    void restart(const model &m,int seed) { m_model=m; m_seed=seed; m_poses.clear(); }'''),
            'vina.cpp': ('parallelmc.mc.max_evals = max_evals;', '''
    extern unsigned requested_steps;
    if(requested_steps) parallelmc.mc.global_steps=requested_steps;'''),
            'monte_carlo.cpp': ('VINA_CHECK(!out.empty());', '''
    extern std::atomic<unsigned long long> observed_calls;
    observed_calls.fetch_add(evalcount,std::memory_order_relaxed);'''),
        }[p.name]
        if text.count(marker) != 1:
            raise ValueError(f'unexpected marker: {p.name}')
        (dest / p.name).write_text('// Modified for external FerrumDock budget comparison.\n'
                                   '#include <atomic>\n' + text.replace(marker, marker + extra))
    (dest / 'budget.cpp').write_text(MAIN)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('new_directory', type=Path)
    args = parser.parse_args()
    prepare(args.source, args.new_directory)
