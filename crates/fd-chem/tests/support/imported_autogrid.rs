use fd_chem::{parse_ligand_pdbqt, sha256_hex};
use fd_core::Vec3;
use fd_scoring::ad4::Ad4AtomType;
use fd_scoring::ad4_map::{Ad4GridMap, Ad4MapSet};
use std::path::PathBuf;

pub fn load() -> (fd_chem::RawPdbqtLigand, Ad4MapSet) {
    let dir = PathBuf::from(
        std::env::var_os("FD_AD4_1IEP_SOLUTION").expect("upstream 1IEP solution directory"),
    );
    let read = |name: &str, digest: &str| {
        let bytes = std::fs::read(dir.join(name)).unwrap();
        assert_eq!(sha256_hex(&bytes), digest, "{name}");
        String::from_utf8(bytes).unwrap()
    };
    let ligand = parse_ligand_pdbqt(&read(
        "1iep_ligand.pdbqt",
        "15fb35648d8c18c70317842f3a0631b73a19429c710a037ab07310084d579bb8",
    ))
    .unwrap();
    let mut affinity = Vec::new();
    let mut elec = None;
    let mut desolv = None;
    for (channel, digest) in [
        (
            "A",
            "18b60a067c38b79f632c74019af9daac0565e085ade5e621ff898b9d5f03ef72",
        ),
        (
            "C",
            "08c8add69b342a2f05d224ebb52196071e665923b26bad10d8fc04b7962d6c06",
        ),
        (
            "HD",
            "75839e51dc93a7659683f6e0d207a5f4fd9f93b4909ad0bd3d45fe44bddda944",
        ),
        (
            "N",
            "fb9ed06e3dfb8305a3b99905cb98a0c26db47be840f3b84519e22ba9521d51ea",
        ),
        (
            "NA",
            "9bce4fd0be047a7677d25b592b22423c2107ca8fbdddb63b8c808dae95e69a17",
        ),
        (
            "OA",
            "674b420750fe589b6c62fb83e92d9c247efcf7aadba8dad1692a8832cdf50945",
        ),
        (
            "e",
            "8ece2fdbaa2aea62ab661970c86888f2f0ca5cb8ae78129a8d11eab2770371c4",
        ),
        (
            "d",
            "18ceae48f80ad29f73cf7b0b78d9a20a8956ce0ddd66d3778fb84d1b5a08fb18",
        ),
    ] {
        let map = Ad4GridMap::parse_ascii(&read(&format!("1iep_receptor.{channel}.map"), digest))
            .unwrap();
        match channel {
            "e" => elec = Some(map),
            "d" => desolv = Some(map),
            _ => affinity.push((channel.parse::<Ad4AtomType>().unwrap(), map)),
        }
    }
    let maps = Ad4MapSet::new(affinity, elec.unwrap(), desolv.unwrap()).unwrap();
    (ligand, maps)
}

pub fn epdb_references() -> [(Vec3, f64); 3] {
    [
        (Vec3::new(-0.571, 0.110, -0.307), -11.7581),
        (Vec3::ZERO, -16.4600),
        (Vec3::new(0.311, -0.137, 0.479), -14.0842),
    ]
}
