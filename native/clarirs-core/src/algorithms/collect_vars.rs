use std::collections::{BTreeSet, HashSet};

use crate::prelude::*;

use super::walk::walk;

#[expect(clippy::mutable_key_type)]
pub fn collect_vars<'c>(ast: &AstRef<'c>) -> Result<HashSet<AstRef<'c>>, ClarirsError> {
    let mut interesting: BTreeSet<InternedString> = ast.variables().clone();
    let mut vars = HashSet::with_capacity(interesting.len());

    walk(
        ast.clone(),
        |node| {
            if interesting.is_empty() || !node.symbolic() {
                return Ok(Some(()));
            }
            // A variable leaf has exactly one name. Take the first
            // occurrence in traversal order, including its annotations.
            if node.is_leaf() {
                if let Some(name) = node.variables().first()
                    && interesting.remove(name)
                {
                    vars.insert(node.clone());
                }
                return Ok(Some(()));
            }
            // A non-leaf only needs a yes/no test. Avoid cloning every
            // matching name into a temporary vector on the way down.
            Ok(node.variables().is_disjoint(&interesting).then_some(()))
        },
        |_, _| Ok(()),
        &(),
    )?;

    Ok(vars)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[expect(clippy::mutable_key_type)]
    fn mixed_leaves_keep_the_first_occurrence() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let x = ctx.bvs("x", 8)?;
        let tagged =
            x.clone()
                .annotate([Annotation::new(AnnotationType::Uninitialized, false, false)])?;
        let flag = ctx.bools("flag")?;
        let y = ctx.bvs("y", 8)?;
        let pair = ctx.concat([tagged.clone(), x.clone(), y.clone()])?;
        let other = ctx.concat([x, y.clone(), y.clone()])?;
        let root = ctx.ite(&flag, pair, other)?;
        let vars = collect_vars(&root)?;
        assert_eq!(vars.len(), 3);
        assert!(vars.contains(&flag));
        assert!(vars.contains(&tagged));
        assert!(vars.contains(&y));
        assert!(collect_vars(&ctx.boolv(false)?)?.is_empty());
        Ok(())
    }

    #[test]
    #[expect(clippy::mutable_key_type)]
    fn test_collect_vars() -> Result<(), ClarirsError> {
        let ctx = Context::new();

        let ast = ctx.add(
            &ctx.bvs("a", 64)?,
            &ctx.mul(&ctx.bvs("b", 64)?, &ctx.bvs("c", 64)?)?,
        )?;
        let var_ast = ast.clone();

        let vars = collect_vars(&var_ast)?;

        assert_eq!(vars.len(), 3);

        Ok(())
    }

    #[test]
    #[expect(clippy::mutable_key_type)]
    fn test_collect_vars_with_repeated_vars() -> Result<(), ClarirsError> {
        let ctx = Context::new();

        let ast = ctx.add(
            &ctx.bvs("a", 64)?,
            &ctx.mul(&ctx.bvs("a", 64)?, &ctx.bvs("c", 64)?)?,
        )?;
        let var_ast = ast.clone();

        let vars = collect_vars(&var_ast)?;

        assert_eq!(vars.len(), 2);

        Ok(())
    }
}
