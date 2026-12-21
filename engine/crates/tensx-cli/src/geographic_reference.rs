//! Offline references to nearby populated places. These are not municipal boundaries.
use flate2::read::GzDecoder;
use std::{fmt, io::Read, sync::OnceLock};

pub struct GeographicReference {
    pub name: String,
    pub region: String,
    pub country: String,
    pub distance_km: f64,
}

impl GeographicReference {
    pub fn label(&self) -> String {
        let area = if self.region.is_empty() { &self.country } else { &self.region };
        format!("{}, {area}", self.name)
    }
}

impl fmt::Display for GeographicReference {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}, {} (localidade de referência a aproximadamente {:.0} km)",
            self.label(), self.country, self.distance_km)
    }
}

struct Place {
    name: String,
    region: String,
    country: String,
    unit: [f64; 3],
}

fn unit_vector(latitude: f64, longitude: f64) -> [f64; 3] {
    let (lat, lon) = (latitude.to_radians(), longitude.to_radians());
    [lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin()]
}

fn places() -> &'static [Place] {
    static PLACES: OnceLock<Vec<Place>> = OnceLock::new();
    PLACES.get_or_init(|| {
        let mut text = String::new();
        if GzDecoder::new(&include_bytes!("geographic-reference.tsv.gz")[..])
            .read_to_string(&mut text)
            .is_err()
        {
            return Vec::new();
        }
        text.lines()
            .filter_map(|line| {
                let mut fields = line.split('\t');
                let lat: f64 = fields.next()?.parse().ok()?;
                let lon: f64 = fields.next()?.parse().ok()?;
                if !lat.is_finite() || !lon.is_finite() || lat.abs() > 90.0 || lon.abs() > 180.0 {
                    return None;
                }
                Some(Place {
                    name: fields.next()?.to_owned(),
                    region: fields.next()?.to_owned(),
                    country: fields.next()?.to_owned(),
                    unit: unit_vector(lat, lon),
                })
            })
            .collect()
    })
}

/// Returns a nearby reference only within 35 km. It does not establish the user's city.
pub fn nearby(latitude: f64, longitude: f64) -> Option<GeographicReference> {
    if !latitude.is_finite()
        || !longitude.is_finite()
        || latitude.abs() > 90.0
        || longitude.abs() > 180.0
    {
        return None;
    }
    let unit = unit_vector(latitude, longitude);
    let (place, cosine) = places()
        .iter()
        .map(|p| (p, p.unit.iter().zip(unit).map(|(a, b)| a * b).sum::<f64>()))
        .max_by(|a, b| a.1.total_cmp(&b.1))?;
    let distance_km = cosine.clamp(-1.0, 1.0).acos() * 6371.0;
    if distance_km > 35.0 {
        return None;
    }
    Some(GeographicReference {
        name: place.name.clone(),
        region: place.region.clone(),
        country: if place.country == "Brazil" { "Brasil".into() } else { place.country.clone() },
        distance_km,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_nearby_city_without_claiming_a_boundary() {
        let reference = nearby(-27.60, -48.55).unwrap();
        assert_eq!(reference.label(), "Florianópolis, Santa Catarina");
        assert!(reference.to_string().contains("referência"));
    }

    #[test]
    fn does_not_guess_far_away_or_on_invalid_coordinates() {
        assert!(nearby(0.0, -140.0).is_none());
        assert!(nearby(f64::NAN, 0.0).is_none());
        assert!(nearby(91.0, 0.0).is_none());
    }
}
