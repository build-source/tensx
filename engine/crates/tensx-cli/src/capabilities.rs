//! Offline discovery for humans, scripts and agents.
use anyhow::{Context, Result};
use clap::CommandFactory;
use serde_json::{json, Value};
use std::sync::OnceLock;

const REFERENCE: &str = include_str!("../../../../docs/reference/admin-operations.json");
static CATALOG: OnceLock<Value> = OnceLock::new();

fn catalog() -> &'static Value {
    CATALOG.get_or_init(|| serde_json::from_str(REFERENCE).expect("referência JSON inválida"))
}

pub fn describe(name: &str) -> Result<Value> {
    let op = catalog()["operations"]
        .get(name)
        .with_context(|| format!("Operação desconhecida: {name}"))?;
    let mut result = op.clone();
    result["name"] = json!(name);
    Ok(result)
}

fn command_tree(cmd: &clap::Command) -> Value {
    let args: Vec<_> = cmd.get_arguments().map(|arg| {
        let defaults: Vec<_> = arg.get_default_values().iter().map(|v| v.to_string_lossy()).collect();
        json!({"id":arg.get_id().as_str(),"long":arg.get_long(),"short":arg.get_short().map(|c| c.to_string()),
            "required":arg.is_required_set(),"positional":arg.is_positional(),
            "value_names":arg.get_value_names().map(|names| names.iter().map(ToString::to_string).collect::<Vec<_>>()),
            "possible_values":arg.get_possible_values().iter().map(|v| v.get_name().to_owned()).collect::<Vec<_>>(),"action":format!("{:?}",arg.get_action()),
            "help":arg.get_long_help().or_else(|| arg.get_help()).map(ToString::to_string),
            "default_values":defaults})
    }).collect();
    let commands: Vec<_> = cmd.get_subcommands().map(command_tree).collect();
    json!({"name":cmd.get_name(),"about":cmd.get_long_about().or_else(||cmd.get_about()).map(ToString::to_string),
        "arguments":args,"commands":commands})
}

pub fn print_all() -> Result<()> {
    let cli = crate::Cli::command();
    let result = json!({"format_version":1,"tensx_version":env!("CARGO_PKG_VERSION"),
        "cli":command_tree(&cli),"administration":catalog(),"architectures":tensx_architectures::all(),
        "discovery":{"cli":"tensx --help","operation":"tensx admin describe NOME",
            "mcp":"tensx mcp serve","openapi":"tensx admin openapi","server_required_for_admin":true}});
    println!("{}", serde_json::to_string_pretty(&result)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn every_operation_has_a_matching_schema() {
        for (name, method, path) in crate::control::all_operations() {
            let op = describe(name).unwrap();
            assert_eq!(op["method"], *method);
            assert_eq!(op["path"], *path);
            assert_eq!(op["inputSchema"]["type"], "object");
        }
    }
}
