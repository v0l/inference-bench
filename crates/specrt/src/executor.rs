use crate::plan::{Op, Plan};
use crate::spec::Block;
use anyhow::Result;

pub trait PlanBackend<R> {
    fn layers(&self) -> usize;
    fn block(&self, layer: usize) -> Block;
    fn sparse(&self, _layer: usize) -> bool {
        false
    }
    fn tail(&self, _layer: usize) -> bool {
        false
    }
    fn run_op(&self, op: &Op, layer: Option<usize>, run: &R) -> Result<()>;
    fn enter_layer(&self, _layer: usize) -> Result<()> {
        Ok(())
    }
    fn leave_layer(&self, _layer: usize) -> Result<()> {
        Ok(())
    }
}

pub fn run_ops<R, B: PlanBackend<R>>(be: &B, ops: &[Op], layer: Option<usize>, run: &R) -> Result<()> {
    for op in ops {
        be.run_op(op, layer, run)?;
    }
    Ok(())
}

pub fn run_plan<R, B: PlanBackend<R>>(be: &B, plan: &Plan, run: &R, after_layer: &mut dyn FnMut(usize) -> Result<()>) -> Result<()> {
    run_plan_ops(be, plan, run, after_layer, &mut |_, _, _| Ok(()))
}

pub fn run_plan_ops<R, B: PlanBackend<R>>(
    be: &B,
    plan: &Plan,
    run: &R,
    after_layer: &mut dyn FnMut(usize) -> Result<()>,
    after_op: &mut dyn FnMut(Option<usize>, usize, &Op) -> Result<()>,
) -> Result<()> {
    let each = |ops: &[Op], layer: Option<usize>, after_op: &mut dyn FnMut(Option<usize>, usize, &Op) -> Result<()>| -> Result<()> {
        for (i, op) in ops.iter().enumerate() {
            be.run_op(op, layer, run)?;
            after_op(layer, i, op)?;
        }
        Ok(())
    };
    each(&plan.head, None, after_op)?;
    for i in 0..be.layers() {
        be.enter_layer(i)?;
        each(plan.layer_for(be.block(i), be.sparse(i), be.tail(i)), Some(i), after_op)?;
        each(&plan.per_layer, Some(i), after_op)?;
        be.leave_layer(i)?;
        after_layer(i)?;
    }
    each(&plan.tail, None, after_op)
}
