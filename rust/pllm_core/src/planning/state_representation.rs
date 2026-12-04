//! Physical state reservations validated before scheduling.

use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub(crate) enum StateDeviceKind {
    Cpu,
    Cuda,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct StateProviderPlan {
    pub(crate) resource: String,
    pub(crate) device_kind: StateDeviceKind,
    layout_id: u64,
    max_admitted_lineages: u64,
    page_capacities: Vec<u64>,
    pub(crate) reserved_bytes: u64,
    #[serde(default)]
    host_bytes: u64,
    #[serde(default)]
    pub(crate) in_place_fields: Vec<u64>,
    pub(crate) capabilities: Vec<String>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct StateRepresentationDecision {
    pub(crate) plans: Vec<StateProviderPlan>,
    pub(crate) reserved_bytes: u64,
}

pub(crate) fn decode_decision(payload: &str) -> Result<StateRepresentationDecision, String> {
    serde_json::from_str(payload)
        .map_err(|source| format!("invalid StateRepresentationDecision: {source}"))
}

pub(super) fn check_decision(
    decision: &StateRepresentationDecision,
    state_page_budget_bytes: u64,
) -> Result<(), String> {
    if decision
        .plans
        .windows(2)
        .any(|pair| pair[0].device_kind != pair[1].device_kind)
    {
        return Err("state pages must use one device kind".into());
    }
    let required = decision.plans.iter().try_fold(0u64, |bytes, plan| {
        bytes
            .checked_add(plan.reserved_bytes)
            .ok_or("state page reservation exceeds u64")
    })?;
    if required != decision.reserved_bytes {
        return Err("state page reservation must equal the sum of its plans".into());
    }
    if state_page_budget_bytes != 0 && required > state_page_budget_bytes {
        return Err(format!(
            "state pages need at least {required} bytes, but the state-page budget is {state_page_budget_bytes} bytes; \
             lower gpu_memory_utilization to leave at least {} more bytes free, \
             or lower max_num_seqs to reduce request-state storage. \
             If you set ExecutionOptions.state_page_budget_bytes, raise it to at least {required}; \
             for a read-only pretrained lookup table, reduce it or explicitly set placement=\"host\"",
            required - state_page_budget_bytes
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reservations_fit_one_device_and_the_page_budget() {
        let plan = |reserved_bytes| StateProviderPlan {
            resource: "state".into(),
            device_kind: StateDeviceKind::Cpu,
            layout_id: 0,
            max_admitted_lineages: 1,
            page_capacities: vec![2],
            reserved_bytes,
            host_bytes: 0,
            in_place_fields: vec![],
            capabilities: vec![],
        };
        let mut decision = StateRepresentationDecision {
            plans: vec![plan(5), plan(7)],
            reserved_bytes: 12,
        };
        assert!(check_decision(&decision, 12).is_ok());
        assert!(check_decision(&decision, 0).is_ok());
        assert!(check_decision(&decision, 10)
            .unwrap_err()
            .contains("at least 2 more bytes"));
        decision.plans[0].device_kind = StateDeviceKind::Cuda;
        assert!(check_decision(&decision, 0).is_err());
        decision.plans[0] = plan(6);
        assert!(check_decision(&decision, 0).is_err());
        decision.plans[0] = plan(u64::MAX);
        assert!(check_decision(&decision, 0).is_err());
    }
}
