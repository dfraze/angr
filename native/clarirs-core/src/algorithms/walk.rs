use crate::cache::Cache;
use crate::prelude::*;

/// Walks the AST depth-first with an explicit stack, calling `pre_visit` when
/// a node is first reached and `post_visit` once all of its children have been
/// visited (children before parents).
///
/// `pre_visit` returns `Some(result)` to short-circuit: the subtree is skipped,
/// `post_visit` is not called for the node, and `result` stands in for it.
/// Returning `None` descends into the children, whose results are passed to
/// `post_visit` in child order.
///
/// Every result is stored in `cache` under the node's hash, and a node whose
/// hash is already cached is not visited at all, so shared subtrees (ASTs are
/// DAGs) are processed once per cache lifetime. Pass `&()` to disable caching.
pub fn walk<'c, T>(
    ast: AstRef<'c>,
    mut pre_visit: impl FnMut(&AstRef<'c>) -> Result<Option<T>, ClarirsError>,
    mut post_visit: impl FnMut(AstRef<'c>, &[T]) -> Result<T, ClarirsError>,
    cache: &impl Cache<u64, T>,
) -> Result<T, ClarirsError> {
    // A frame borrows its node from the input DAG. Its offset marks the
    // first child result, so ancestors can keep their partial argument
    // lists in the same buffer. A cache hit doesn't need a frame at all.
    let mut path = smallvec::SmallVec::<[(&AstRef<'c>, usize); 8]>::new();
    let mut values = Vec::new();
    let mut node = &ast;

    'visit: loop {
        let mut result = if let Some(cached) = cache.get(&node.hash()) {
            cached
        } else if let Some(value) = pre_visit(node)? {
            cache.insert(node.hash(), &value);
            value
        } else if let Some(child) = node.op().child_ref(0) {
            path.push((node, values.len()));
            node = child;
            continue;
        } else {
            cache.get_or_insert(node.hash(), || post_visit(node.clone(), &[]))?
        };

        while let Some(&(parent, start)) = path.last() {
            values.push(result);
            if let Some(child) = parent.op().child_ref(values.len() - start) {
                node = child;
                continue 'visit;
            }

            // A child visit or another cache user could have filled this
            // entry since the initial lookup. Keep the final cache check.
            result = cache.get_or_insert(parent.hash(), || {
                post_visit(parent.clone(), &values[start..])
            })?;
            values.truncate(start);
            path.pop();
        }
        return Ok(result);
    }
}

#[cfg(test)]
mod tests {
    use crate::cache::GenericCache;

    use super::*;

    #[test]
    fn preserve_pending_children_across_nested_subtrees() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let leaves = (0..64)
            .map(|i| ctx.bvs(format!("v{i}"), 8))
            .collect::<Result<Vec<_>, _>>()?;
        let mut tree = leaves[0].clone();
        let (pairs, tail) = leaves[1..63].as_chunks::<2>();
        assert!(tail.is_empty());
        for [left, right] in pairs {
            tree = ctx.concat([left.clone(), tree, right.clone()])?;
        }
        let first = tree.clone();
        let root = ctx.concat([leaves[63].clone(), tree.clone(), leaves[62].clone(), tree])?;
        let cache = GenericCache::default();
        let mut visited = 0;
        let result = walk(
            root,
            |n| {
                // This leaf is resolved by the pre-visit, including on its
                // later appearance outside the nested tree.
                Ok((n == &leaves[62]).then_some(vec![62]))
            },
            |node, children: &[Vec<usize>]| {
                if node == first {
                    visited += 1;
                }
                if children.is_empty() {
                    return Ok(vec![leaves.iter().position(|leaf| leaf == &node).unwrap()]);
                }
                Ok(children.concat())
            },
            &cache,
        )?;
        let mut expected: Vec<_> = (1..63).step_by(2).rev().collect();
        expected.push(0);
        expected.extend((2..63).step_by(2));
        assert_eq!(
            result,
            [vec![63], expected.clone(), vec![62], expected].concat()
        );
        assert_eq!(visited, 1);
        Ok(())
    }

    #[test]
    fn parent_cached_while_visiting_a_child() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let x = ctx.bvs("x", 8)?;
        let root = ctx.add(&x, ctx.bvs("y", 8)?)?;
        let cache = GenericCache::default();
        let result = walk(
            root.clone(),
            |node| {
                if node == &x {
                    cache.insert(root.hash(), &42);
                }
                Ok(None)
            },
            |node, _| {
                assert!(node.is_leaf());
                Ok(1)
            },
            &cache,
        )?;
        assert_eq!(result, 42);
        Ok(())
    }

    #[test]
    fn test_walk_visits_all_nodes() -> Result<(), ClarirsError> {
        let ctx = Context::new();

        let ast = ctx.add(
            &ctx.bvs("a", 64)?,
            &ctx.mul(&ctx.bvs("b", 64)?, &ctx.bvs("c", 64)?)?,
        )?;
        let var_ast = ast.clone();
        let mut visited = Vec::new();

        walk(
            var_ast,
            |node| {
                visited.push(node.clone());
                Ok(None)
            },
            |_, _| Ok(()),
            &(),
        )
        .unwrap();

        assert_eq!(visited.len(), 5);

        Ok(())
    }

    #[test]
    fn test_walk_post_visit_order() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let x = ctx.bvs("x", 64)?;
        let y = ctx.bvs("y", 64)?;
        let add = ctx.add(&x, &y)?;

        let mut visited = Vec::new();
        walk(
            add.clone(),
            |_| Ok(None),
            |node, children| {
                let node_type = match node.op() {
                    AstOp::BVS(s, _) => format!("var({s})"),
                    AstOp::Add(_) => "add".to_string(),
                    op => format!("other({op:?})"),
                };
                let info = format!("{} with {} children", node_type, children.len());
                visited.push(info.clone());
                Ok(info)
            },
            &(),
        )?;

        assert_eq!(
            visited,
            vec![
                "var(x) with 0 children",
                "var(y) with 0 children",
                "add with 2 children"
            ]
        );
        Ok(())
    }

    #[test]
    fn test_walk_propagates_error() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let x = ctx.bvs("x", 64)?;

        let result = walk(
            x.clone(),
            |_| Ok(None),
            |_node, _children| -> Result<String, ClarirsError> {
                Err(ClarirsError::InvalidArguments("test error".to_string()))
            },
            &(),
        );

        assert!(matches!(result, Err(ClarirsError::InvalidArguments(_))));
        Ok(())
    }

    #[test]
    fn test_walk_reuses_cache() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let x = ctx.bvs("x", 64)?;
        let y = ctx.bvs("y", 64)?;
        let add1 = ctx.add(&x, &y)?;
        let add2 = ctx.add(&x, &y)?;
        let mul = ctx.mul(&add1, &add2)?;

        let cache = GenericCache::default();

        let mut first_visited = Vec::new();
        walk(
            mul.clone(),
            |_| Ok(None),
            |node, _| {
                first_visited.push(node.clone());
                Ok(())
            },
            &cache,
        )?;

        let mut second_visited = Vec::new();
        walk(
            mul.clone(),
            |_| Ok(None),
            |node, _| {
                second_visited.push(node.clone());
                Ok(())
            },
            &cache,
        )?;

        // The shared add(x, y) is processed once; the second walk hits the cache at the root.
        assert_eq!(first_visited, vec![x, y, add1, mul]);
        assert!(second_visited.is_empty());
        Ok(())
    }

    #[test]
    fn test_walk_leaf() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let x = ctx.bvs("x", 64)?;

        let result = walk(
            x.clone(),
            |_| Ok(None),
            |node, _children| Ok(node),
            &GenericCache::default(),
        )?;

        assert_eq!(result, x);
        Ok(())
    }

    #[test]
    fn test_walk_short_circuit() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let x = ctx.bvs("x", 64)?;
        let y = ctx.bvs("y", 64)?;
        let add = ctx.add(&x, &y)?;
        let replacement = ctx.bvv(BitVec::from((99, 64)))?;

        let result = walk(
            add.clone(),
            |_| Ok(Some(replacement.clone())),
            |_, _| panic!("post_visit should not be called"),
            &GenericCache::default(),
        )?;

        assert_eq!(result, replacement);
        Ok(())
    }

    #[test]
    fn test_walk_visits_children_once() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let x = ctx.bvs("x", 64)?;
        let y = ctx.bvs("y", 64)?;
        let add = ctx.add(&x, &y)?;

        let mut pre_visit_count = 0;
        let mut post_visit_count = 0;
        walk(
            add.clone(),
            |_| {
                pre_visit_count += 1;
                Ok(None)
            },
            |node, _children| {
                post_visit_count += 1;
                Ok(node)
            },
            &GenericCache::default(),
        )?;

        assert_eq!(pre_visit_count, 3);
        assert_eq!(post_visit_count, 3);
        Ok(())
    }

    #[test]
    fn test_walk_selective_short_circuit() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let x = ctx.bvs("x", 64)?;
        let y = ctx.bvs("y", 64)?;
        let z = ctx.bvs("z", 64)?;
        let add = ctx.add(&x, &y)?;

        // Replace x with z in add(x, y)
        let result = walk(
            add.clone(),
            |node| {
                if *node == x {
                    Ok(Some(z.clone()))
                } else {
                    Ok(None)
                }
            },
            |node, children| {
                if children.is_empty() {
                    Ok(node)
                } else {
                    Ok(ctx.add(&children[0], &children[1])?)
                }
            },
            &GenericCache::default(),
        )?;

        assert_eq!(result, ctx.add(&z, &y)?);
        Ok(())
    }

    #[test]
    fn test_walk_shared_subtrees_cached() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let x = ctx.bvs("x", 64)?;
        let y = ctx.bvs("y", 64)?;
        let add = ctx.add(&x, &y)?;
        let mul = ctx.mul(&add, &add)?;

        let mut pre_visit_count = 0;
        walk(
            mul.clone(),
            |_| {
                pre_visit_count += 1;
                Ok(None)
            },
            |node, _children| Ok(node),
            &GenericCache::default(),
        )?;

        // mul, add(x, y) once (the second occurrence is cached), x and y.
        assert_eq!(pre_visit_count, 4);
        Ok(())
    }
}
