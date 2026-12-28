use ashen_rust::{bounds, inv3, pack_scene, Instance, PackError};

fn inst<'a>(pos: &'a [f64], nor: &'a [f64]) -> Instance<'a> {
    Instance {
        positions: pos,
        normals: nor,
        transform: [2.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], // scale x2
        position: [10.0, 0.0, 0.0],
        attrs: [1.0, 0.5, 0.25, 0.8, 0.1, 0.0, 0.3],
        casts_shadow: true,
    }
}

#[test]
fn pack_scales_translates_and_renormalizes() {
    // p=(1,2,3) -> (12,2,3); n=(1,0,0) via inv-transpose -> (0.5,0,0) -> (1,0,0)
    let (v, c) = pack_scene(&[inst(&[1.0, 2.0, 3.0], &[1.0, 0.0, 0.0])]).unwrap();
    assert_eq!(v.len(), 13);
    assert_eq!(&v[0..6], &[12.0, 2.0, 3.0, 1.0, 0.0, 0.0]);
    assert_eq!(&v[6..13], &[1.0, 0.5, 0.25, 0.8, 0.1, 0.0, 0.3]);
    assert_eq!(c, vec![12.0, 2.0, 3.0]);
}

#[test]
fn empty_and_singular_and_bad_length() {
    assert_eq!(pack_scene(&[]).unwrap(), (vec![], vec![]));
    let mut bad = inst(&[0.0, 0.0, 0.0], &[0.0, 1.0, 0.0]);
    bad.transform = [0.0; 9];
    assert_eq!(pack_scene(&[bad]).unwrap_err(), PackError::SingularTransform);
    assert!(matches!(
        pack_scene(&[inst(&[0.0, 0.0], &[0.0, 1.0, 0.0])]),
        Err(PackError::BadLength(_))
    ));
    assert!(inv3(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]).is_ok());
}

#[test]
fn bounds_basic() {
    assert_eq!(
        bounds(&[-1.0, 2.0, 0.0, 3.0, -4.0, 5.0]),
        Some(([-1.0, -4.0, 0.0], [3.0, 2.0, 5.0]))
    );
    assert_eq!(bounds(&[]), None);
}
