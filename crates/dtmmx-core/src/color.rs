//! Spectra → colour: CIE 1931 XYZ under the D65 illuminant, then sRGB.
//!
//! Data files (CIE 1931 2° colour matching functions, D65 illuminant) are taken
//! from dtmm (https://github.com/IJSComplexMatter/dtmm, MIT licence).

use std::sync::LazyLock;

/// A tabulated curve: wavelengths (nm, increasing) and one or more value columns.
struct Table {
    wl: Vec<f64>,
    cols: Vec<Vec<f64>>,
}

impl Table {
    /// Parses whitespace-separated columns; the first column is the wavelength.
    fn parse(text: &str) -> Table {
        let mut wl = Vec::new();
        let mut cols: Vec<Vec<f64>> = Vec::new();
        for line in text.lines().filter(|l| !l.trim().is_empty()) {
            let nums: Vec<f64> = line
                .split_whitespace()
                .map(|x| x.parse().expect("bad number in data file"))
                .collect();
            if cols.is_empty() {
                cols = vec![Vec::new(); nums.len() - 1];
            }
            wl.push(nums[0]);
            for (c, &v) in cols.iter_mut().zip(&nums[1..]) {
                c.push(v);
            }
        }
        Table { wl, cols }
    }

    /// Linear interpolation of column `c`; zero outside the tabulated range.
    fn at(&self, c: usize, wavelength: f64) -> f64 {
        let wl = &self.wl;
        if wavelength < wl[0] || wavelength > wl[wl.len() - 1] {
            return 0.0;
        }
        let i = wl.partition_point(|&x| x < wavelength).max(1);
        let t = (wavelength - wl[i - 1]) / (wl[i] - wl[i - 1]);
        self.cols[c][i - 1] * (1.0 - t) + self.cols[c][i] * t
    }
}

// Parsed once, on first use, and shared by all threads afterwards.
static CMF: LazyLock<Table> = LazyLock::new(|| Table::parse(include_str!("../data/CIE1931XYZ.dat")));
static D65: LazyLock<Table> = LazyLock::new(|| Table::parse(include_str!("../data/D65.dat")));

/// CIE 1931 colour matching functions (x̄, ȳ, z̄) at a wavelength in nm.
pub fn cmf(wavelength: f64) -> [f64; 3] {
    [CMF.at(0, wavelength), CMF.at(1, wavelength), CMF.at(2, wavelength)]
}

/// Relative spectral power of the D65 illuminant at a wavelength in nm.
pub fn d65(wavelength: f64) -> f64 {
    D65.at(0, wavelength)
}

/// XYZ colour of a transmission/reflection spectrum under D65 illumination.
/// `wavelengths` must be equally spaced; normalized so that a spectrum of 1 gives Y = 1.
pub fn spectrum_to_xyz(wavelengths: &[f64], spectrum: &[f64]) -> [f64; 3] {
    let mut xyz = [0.0; 3];
    let mut norm = 0.0;

    for (&w, &s) in wavelengths.iter().zip(spectrum) {
        let c = cmf(w);
        let light = d65(w);
        for k in 0..3 {
            xyz[k] += s * light * c[k];
        }
        norm += light * c[1]; // once per wavelength, outside the k loop
    }
    // the sums are complete: normalize once
    if norm > 0.0 {
        for v in xyz.iter_mut() {
            *v /= norm;
        }
    }
    xyz
}

/// sRGB gamma curve for one linear channel in [0, 1].
fn srgb_gamma(v: f64) -> f64 {
    if v <= 0.0031308 {
        12.92 * v                          // linear segment near black
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055  // power law for everything else
    }
}

/// What eye sees -> what the screen must show.
pub fn xyz_to_srgb(xyz: [f64; 3]) -> [f64; 3] {
    const M: [[f64; 3]; 3] = [
        [3.2404542, -1.5371385, -0.4985314],
        [-0.9692660, 1.8760108, 0.0415560],
        [0.0556434, -0.2040259, 1.0572252],
    ];
    let mut rgb = [0.0; 3];
    for i in 0..3 {
        let lin = M[i][0]*xyz[0] + M[i][1]*xyz[1] + M[i][2]*xyz[2];
        rgb[i] = srgb_gamma(lin.clamp(0.0, 1.0));
    }
    rgb
}

#[cfg(test)]
mod tests {
    use super::*;

    fn visible() -> Vec<f64> {
        (0..=80).map(|k| 380.0 + 5.0 * k as f64).collect()
    }

    #[test]
    fn data_files_load() {
        assert!((cmf(555.0)[1] - 1.0).abs() < 1e-3); // ȳ peaks at 1 near 555 nm
        assert!((d65(560.0) - 100.0).abs() < 1.0);    // D65 is normalized to 100 at 560 nm
        assert_eq!(cmf(900.0), [0.0; 3]);             // outside the table
    }

    #[test]
    fn full_transmission_is_white() {
        let wl = visible();
        let rgb = xyz_to_srgb(spectrum_to_xyz(&wl, &vec![1.0; wl.len()]));
        println!("white: {:?}", rgb);
        for v in rgb {
            assert!((v - 1.0).abs() < 2e-3);
        }
    }

    #[test]
    fn half_transmission_is_srgb_mid_gray_and_zero_is_black() {
        let wl = visible();
        let gray = xyz_to_srgb(spectrum_to_xyz(&wl, &vec![0.5; wl.len()]));
        for v in gray {
            assert!((v - srgb_gamma(0.5)).abs() < 2e-3); // ≈ 0.735, not 0.5: the gamma curve
        }
        assert_eq!(xyz_to_srgb(spectrum_to_xyz(&wl, &vec![0.0; wl.len()])), [0.0; 3]);
    }

    #[test]
    fn red_spectrum_looks_red() {
        let wl = visible();
        let spec: Vec<f64> = wl.iter().map(|&w| if w > 600.0 { 1.0 } else { 0.0 }).collect();
        let rgb = xyz_to_srgb(spectrum_to_xyz(&wl, &spec));
        assert!(rgb[0] > 0.8 && rgb[1] < 0.6 && rgb[2] < 0.2, "{:?}", rgb);
    }

    #[test]
    fn debug_steps() {
        let wl = visible();
        let xyz = spectrum_to_xyz(&wl, &vec![1.0; wl.len()]);
        println!("xyz of white:        {:?}   (expected ≈ [0.9505, 1.0, 1.0888])", xyz);
        println!("srgb of D65 white:   {:?}   (expected ≈ [1, 1, 1])", xyz_to_srgb([0.95047, 1.0, 1.08883]));
        println!("gamma(0.5), gamma(1): {} {}   (expected 0.7354, 1.0)", srgb_gamma(0.5), srgb_gamma(1.0));
    }
}