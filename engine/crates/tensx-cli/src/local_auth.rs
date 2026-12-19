//! Short-lived browser sessions for a Studio protected by an API key.
use axum::{
    extract::State,
    http::{header, HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    Json,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

const COOKIE: &str = "tensx_local_session";
const TTL: Duration = Duration::from_secs(12 * 60 * 60);
#[derive(Default)]
pub struct LocalAuth {
    state: Mutex<SessionState>,
}
#[derive(Default)]
struct SessionState {
    sessions: HashMap<[u8; 32], Instant>,
    attempts: Vec<Instant>,
}
fn digest(s: &str) -> [u8; 32] {
    Sha256::digest(s.as_bytes()).into()
}
fn equal(a: &str, b: &str) -> bool {
    digest(a)
        .iter()
        .zip(digest(b))
        .fold(0u8, |acc, (x, y)| acc | (x ^ y))
        == 0
}
fn cookie(headers: &HeaderMap) -> Option<&str> {
    headers
        .get(header::COOKIE)?
        .to_str()
        .ok()?
        .split(';')
        .filter_map(|part| part.trim().split_once('='))
        .find_map(|(k, v)| (k == COOKIE).then_some(v))
}
impl LocalAuth {
    pub fn valid(&self, headers: &HeaderMap) -> bool {
        let Some(token) = cookie(headers) else {
            return false;
        };
        let Ok(state) = self.state.lock() else {
            return false;
        };
        state
            .sessions
            .get(&digest(token))
            .is_some_and(|expiry| *expiry > Instant::now())
    }
}
pub async fn login(
    State(app): State<Arc<crate::server::AppState>>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    let Some(expected) = app.cfg.api_key.as_ref() else {
        return Json(json!({"ok":true})).into_response();
    };
    let mut state = app
        .local_auth
        .state
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let now = Instant::now();
    state
        .attempts
        .retain(|t| now.duration_since(*t) < Duration::from_secs(60));
    state.sessions.retain(|_, expires| *expires > now);
    if state.attempts.len() >= 20 {
        return (
            StatusCode::TOO_MANY_REQUESTS,
            Json(json!({"error":"Tente novamente em um minuto"})),
        )
            .into_response();
    }
    if !body["key"].as_str().is_some_and(|key| equal(key, expected)) {
        state.attempts.push(now);
        return (
            StatusCode::UNAUTHORIZED,
            Json(json!({"error":"Chave inválida"})),
        )
            .into_response();
    }
    if state.sessions.len() >= 64 {
        return (
            StatusCode::TOO_MANY_REQUESTS,
            Json(json!({"error":"Limite de sessões atingido"})),
        )
            .into_response();
    }
    let mut random = [0u8; 32];
    if getrandom::getrandom(&mut random).is_err() {
        return StatusCode::INTERNAL_SERVER_ERROR.into_response();
    }
    let token = hex::encode(random);
    state.sessions.insert(digest(&token), now + TTL);
    let secure = headers
        .get(header::ORIGIN)
        .and_then(|h| h.to_str().ok())
        .is_some_and(|s| s.starts_with("https://"));
    let value = format!(
        "{COOKIE}={token}; Path=/; HttpOnly; SameSite=Strict; Max-Age={}{}",
        TTL.as_secs(),
        if secure { "; Secure" } else { "" }
    );
    (
        [
            (header::SET_COOKIE, value),
            (header::CACHE_CONTROL, "no-store".to_owned()),
        ],
        Json(json!({"ok":true})),
    )
        .into_response()
}
pub async fn logout(
    State(app): State<Arc<crate::server::AppState>>,
    headers: HeaderMap,
) -> Response {
    if let Some(token) = cookie(&headers) {
        if let Ok(mut state) = app.local_auth.state.lock() {
            state.sessions.remove(&digest(token));
        }
    }
    (
        [
            (
                header::SET_COOKIE,
                format!("{COOKIE}=; Path=/; HttpOnly; SameSite=Strict; Max-Age=0"),
            ),
            (header::CACHE_CONTROL, "no-store".to_owned()),
        ],
        Json(json!({"ok":true})),
    )
        .into_response()
}
