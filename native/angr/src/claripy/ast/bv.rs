#![allow(non_snake_case)]

use std::iter::once;
use std::sync::atomic::{AtomicUsize, Ordering};

use clarirs_num::bitvec::BitVecError;
use num_bigint::{BigInt, BigUint, Sign};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::types::{PyBytes, PyInt, PySlice};

use crate::claripy::ast::fp::{PyFSort, PyRM};
use crate::claripy::ast::{and, not, or, xor};
use crate::claripy::prelude::*;
use crate::claripy::pyslicemethodsext::PySliceMethodsExt;

static BVS_COUNTER: AtomicUsize = AtomicUsize::new(0);

/// The operators, methods and module functions use the same literal
/// comparisons. Width inference and error reporting stay with each caller.
#[derive(Clone, Copy)]
enum Comparison {
    Eq,
    Ne,
    Ult,
    Ule,
    Ugt,
    Uge,
    Slt,
    Sle,
    Sgt,
    Sge,
}

impl Comparison {
    fn fold(self, lhs: &BitVec, rhs: &BitVec) -> Result<bool, BitVecError> {
        Ok(match self {
            Self::Eq => lhs == rhs,
            Self::Ne => lhs != rhs,
            Self::Ult => lhs < rhs,
            Self::Ule => lhs <= rhs,
            Self::Ugt => lhs > rhs,
            Self::Uge => lhs >= rhs,
            Self::Slt => lhs.signed_lt(rhs)?,
            Self::Sle => lhs.signed_le(rhs)?,
            Self::Sgt => lhs.signed_gt(rhs)?,
            Self::Sge => lhs.signed_ge(rhs)?,
        })
    }

    fn apply<'py>(
        self,
        py: Python<'py>,
        lhs: &AstRef<'static>,
        rhs: &AstRef<'static>,
        error_on_dbz: bool,
    ) -> Result<Bound<'py, Bool>, ClaripyError> {
        if let (AstOp::BVV(x), AstOp::BVV(y)) = (lhs.op(), rhs.op())
            && x.len() > 0
            && lhs.annotations().is_empty()
            && rhs.annotations().is_empty()
        {
            return Bool::new(py, &GLOBAL_CONTEXT.boolv(self.fold(x, y)?)?);
        }
        let expr = match self {
            Self::Eq => GLOBAL_CONTEXT.eq_(lhs, rhs),
            Self::Ne => GLOBAL_CONTEXT.neq(lhs, rhs),
            Self::Ult => GLOBAL_CONTEXT.ult(lhs, rhs),
            Self::Ule => GLOBAL_CONTEXT.ule(lhs, rhs),
            Self::Ugt => GLOBAL_CONTEXT.ugt(lhs, rhs),
            Self::Uge => GLOBAL_CONTEXT.uge(lhs, rhs),
            Self::Slt => GLOBAL_CONTEXT.slt(lhs, rhs),
            Self::Sle => GLOBAL_CONTEXT.sle(lhs, rhs),
            Self::Sgt => GLOBAL_CONTEXT.sgt(lhs, rhs),
            Self::Sge => GLOBAL_CONTEXT.sge(lhs, rhs),
        }?;
        Bool::new(py, &expr.simplify_ext(true, error_on_dbz)?)
    }
}

#[pyclass(extends=Bits, subclass, frozen, weakref, module="angr.rustylib.claripy.ast.bv")]
pub struct BV {
    pub(crate) inner: AstRef<'static>,
}

impl AstWrapper for BV {
    fn inner(&self) -> &AstRef<'static> {
        &self.inner
    }
}

ast_wrapper!(BV, PY_BV_CACHE, |base, inner| {
    PyClassInitializer::from(base)
        .add_subclass(Bits::new())
        .add_subclass(BV { inner })
});

/// Expose unsigned machine words without allocating an intermediate BigUint.
pub(crate) fn bitvec_to_int<'py>(py: Python<'py>, value: &BitVec) -> PyResult<Bound<'py, PyAny>> {
    match value.to_u64() {
        Some(n) => n.into_bound_py_any(py),
        None => value.to_biguint().into_bound_py_any(py),
    }
}

impl BV {
    fn map_concrete<T>(
        &self,
        convert: impl FnOnce(&BitVec) -> T,
    ) -> Result<Option<T>, ClaripyError> {
        if let AstOp::BVV(value) = self.inner.op() {
            return Ok(Some(convert(value)));
        }
        Ok(match self.inner.simplify_ext(false, false)?.op() {
            AstOp::BVV(value) => Some(convert(value)),
            _ => None,
        })
    }

    pub fn concrete_value(&self) -> Result<Option<BigUint>, ClaripyError> {
        self.map_concrete(|bv| bv.to_biguint())
    }

    /// Python operators immediately simplify their result. For two plain
    /// literals, use the same fixed-width operations as the simplifier without
    /// interning a temporary operator node. Keep coercion and annotations on
    /// the ordinary path.
    #[inline]
    fn binary_op<'py>(
        &self,
        py: Python<'py>,
        other: CoerceBV,
        fold: impl FnOnce(BitVec, BitVec) -> Result<BitVec, BitVecError>,
        build: impl FnOnce(&AstRef<'static>, &AstRef<'static>) -> Result<AstRef<'static>, ClarirsError>,
    ) -> Result<Bound<'py, BV>, ClaripyError> {
        // A Python integer is already available here. Apply the same
        // width conversion as unpack_like without interning a temporary BVV.
        if let AstOp::BVV(x) = self.inner.op()
            && x.len() > 0
            && self.inner.annotations().is_empty()
            && let CoerceBV::Int(n) = other
        {
            let rhs = n.to_bv(py, x.len())?;
            return Self::fold_binary(py, fold(x.clone(), rhs));
        }
        Self::binary_terms(
            py,
            &self.inner,
            &other.unpack_like(&self.inner)?,
            fold,
            build,
        )
    }

    #[inline]
    fn binary_terms<'py>(
        py: Python<'py>,
        lhs: &AstRef<'static>,
        rhs: &AstRef<'static>,
        fold: impl FnOnce(BitVec, BitVec) -> Result<BitVec, BitVecError>,
        build: impl FnOnce(&AstRef<'static>, &AstRef<'static>) -> Result<AstRef<'static>, ClarirsError>,
    ) -> Result<Bound<'py, BV>, ClaripyError> {
        if let (AstOp::BVV(x), AstOp::BVV(y)) = (lhs.op(), rhs.op())
            && x.len() > 0
            && lhs.annotations().is_empty()
            && rhs.annotations().is_empty()
        {
            return Self::fold_binary(py, fold(x.clone(), y.clone()));
        }
        BV::new(py, &build(lhs, rhs)?.simplify_ext(true, true)?)
    }

    #[inline]
    fn compare<'py>(
        &self,
        py: Python<'py>,
        other: CoerceBV,
        op: Comparison,
    ) -> Result<Bound<'py, Bool>, ClaripyError> {
        if let AstOp::BVV(x) = self.inner.op()
            && x.len() > 0
            && self.inner.annotations().is_empty()
            && let CoerceBV::Int(n) = other
        {
            // Use the same truncation as unpack_like, without interning the integer.
            let y = n.to_bv(py, x.len())?;
            return Bool::new(py, &GLOBAL_CONTEXT.boolv(op.fold(x, &y)?)?);
        }
        op.apply(py, &self.inner, &other.unpack_like(&self.inner)?, false)
    }

    fn fold_binary<'py>(
        py: Python<'py>,
        value: Result<BitVec, BitVecError>,
    ) -> Result<Bound<'py, BV>, ClaripyError> {
        let value = value.map_err(|err| match err {
            BitVecError::DivisionByZero => ClaripyError::DivisionByZero,
            other => ClaripyError::from(other),
        })?;
        BV::new(py, &GLOBAL_CONTEXT.bvv(value)?)
    }

    #[inline]
    fn unary_op<'py>(
        &self,
        py: Python<'py>,
        fold: impl FnOnce(BitVec) -> Result<BitVec, BitVecError>,
        build: impl FnOnce(&AstRef<'static>) -> Result<AstRef<'static>, ClarirsError>,
    ) -> Result<Bound<'py, BV>, ClaripyError> {
        let result = if let AstOp::BVV(x) = self.inner.op()
            && x.len() > 0
            && self.inner.annotations().is_empty()
        {
            GLOBAL_CONTEXT.bvv(fold(x.clone())?)?
        } else {
            build(&self.inner)?.simplify_ext(true, true)?
        };
        BV::new(py, &result)
    }

    // Return the AST so a Python slice can finish simplifying it before
    // creating a single wrapper. Partial register reads use this path.
    #[inline]
    fn extract_bits(&self, high: u32, low: u32) -> Result<AstRef<'static>, ClaripyError> {
        if let AstOp::BVV(value) = self.inner.op()
            && self.inner.annotations().is_empty()
            && low <= high
            && high < value.len()
        {
            return Ok(GLOBAL_CONTEXT.bvv(value.extract(low, high)?)?);
        }
        Ok(GLOBAL_CONTEXT
            .extract(&self.inner, high, low)?
            .simplify_ext(true, true)?)
    }

    /// Shared with native VEX partial-register reads. Like __getitem__,
    /// apply the final slice simplification before constructing a wrapper.
    pub(crate) fn slice_bits<'py>(
        &self,
        py: Python<'py>,
        high: u32,
        low: u32,
    ) -> Result<Bound<'py, BV>, ClaripyError> {
        let part = self.extract_bits(high, low)?;
        BV::new(py, &part.simplify_ext(true, false)?)
    }

    #[inline]
    pub(crate) fn extend_bits(
        &self,
        amount: u32,
        signed: bool,
    ) -> Result<AstRef<'static>, ClaripyError> {
        if let AstOp::BVV(value) = self.inner.op()
            && self.inner.annotations().is_empty()
            && value.len() > 0
            && value.len().checked_add(amount).is_some()
        {
            if amount == 0 {
                return Ok(self.inner.clone());
            }
            let extended = if signed {
                value.sign_extend(amount)?
            } else {
                value.zero_extend(amount)?
            };
            return Ok(GLOBAL_CONTEXT.bvv(extended)?);
        }
        let expr = if signed {
            GLOBAL_CONTEXT.sign_ext(&self.inner, amount)?
        } else {
            GLOBAL_CONTEXT.zero_ext(&self.inner, amount)?
        };
        Ok(expr.simplify_ext(true, true)?)
    }
}

#[pymethods]
impl BV {
    #[new]
    #[pyo3(signature = (op, args, annotations=None))]
    pub fn py_new<'py>(
        py: Python<'py>,
        op: &str,
        args: Vec<Py<PyAny>>,
        annotations: Option<Vec<Bound<'py, PyAnnotation>>>,
    ) -> Result<Py<BV>, ClaripyError> {
        let inner = match op {
            "BVS" => GLOBAL_CONTEXT.bvs(args[0].extract::<String>(py)?, args[1].extract(py)?)?,
            "BVV" => GLOBAL_CONTEXT.bvv(BitVec::from((
                args[0].extract::<BigUint>(py)?,
                args[1].extract::<u32>(py)?,
            )))?,
            "__and__" => GLOBAL_CONTEXT.and(args.asts::<BV>(py)?)?,
            "__or__" => GLOBAL_CONTEXT.or(args.asts::<BV>(py)?)?,
            "__xor__" => GLOBAL_CONTEXT.xor(args.asts::<BV>(py)?)?,
            "__neg__" => GLOBAL_CONTEXT.neg(&args.ast::<BV>(py, 0)?)?,
            "__invert__" => GLOBAL_CONTEXT.not(&args.ast::<BV>(py, 0)?)?,
            "__add__" => GLOBAL_CONTEXT.add_many(args.asts::<BV>(py)?)?,
            "__sub__" => GLOBAL_CONTEXT.sub(&args.ast::<BV>(py, 0)?, &args.ast::<BV>(py, 1)?)?,
            "__mul__" => GLOBAL_CONTEXT.mul_many(args.asts::<BV>(py)?)?,
            "__floordiv__" => {
                GLOBAL_CONTEXT.udiv(&args.ast::<BV>(py, 0)?, &args.ast::<BV>(py, 1)?)?
            }
            "SDiv" => GLOBAL_CONTEXT.sdiv(&args.ast::<BV>(py, 0)?, &args.ast::<BV>(py, 1)?)?,
            "__mod__" => GLOBAL_CONTEXT.urem(&args.ast::<BV>(py, 0)?, &args.ast::<BV>(py, 1)?)?,
            "SMod" => GLOBAL_CONTEXT.srem(&args.ast::<BV>(py, 0)?, &args.ast::<BV>(py, 1)?)?,
            "__lshift__" => GLOBAL_CONTEXT.shl(&args.ast::<BV>(py, 0)?, &args.ast::<BV>(py, 1)?)?,
            "LShR" => GLOBAL_CONTEXT.lshr(&args.ast::<BV>(py, 0)?, &args.ast::<BV>(py, 1)?)?,
            "__rshift__" => {
                GLOBAL_CONTEXT.ashr(&args.ast::<BV>(py, 0)?, &args.ast::<BV>(py, 1)?)?
            }
            "RotateLeft" => {
                GLOBAL_CONTEXT.rotate_left(&args.ast::<BV>(py, 0)?, &args.ast::<BV>(py, 1)?)?
            }
            "RotateRight" => {
                GLOBAL_CONTEXT.rotate_right(&args.ast::<BV>(py, 0)?, &args.ast::<BV>(py, 1)?)?
            }
            "ZeroExt" => GLOBAL_CONTEXT.zero_ext(&args.ast::<BV>(py, 1)?, args[0].extract(py)?)?,
            "SignExt" => GLOBAL_CONTEXT.sign_ext(&args.ast::<BV>(py, 1)?, args[0].extract(py)?)?,
            "Extract" => GLOBAL_CONTEXT.extract(
                &args.ast::<BV>(py, 2)?,
                args[0].extract(py)?,
                args[1].extract(py)?,
            )?,
            "Concat" => {
                let concat_args: Vec<_> = args.asts::<BV>(py)?;
                GLOBAL_CONTEXT.concat(concat_args)?
            }
            "Union" | "Intersection" => {
                let set_args: Vec<_> = args.asts::<BV>(py)?;
                if op == "Union" {
                    GLOBAL_CONTEXT.union(set_args)?
                } else {
                    GLOBAL_CONTEXT.intersection(set_args)?
                }
            }
            "Reverse" => GLOBAL_CONTEXT.byte_reverse(&args.ast::<BV>(py, 0)?)?,
            "fpToIEEEBV" => GLOBAL_CONTEXT.fp_to_ieeebv(&args.ast::<FP>(py, 0)?)?,
            // "fpToUBV" => GLOBAL_CONTEXT.fp_to_ubv(
            //     &args.ast::<FP>(py, 0)?,
            // )?,
            // "fpToSBV" => GLOBAL_CONTEXT.fp_to_sbv(
            //     &args.ast::<FP>(py, 0)?,
            // )?,
            "StrLen" => GLOBAL_CONTEXT.str_len(&args.ast::<PyAstString>(py, 0)?)?,
            "StrIndexOf" => GLOBAL_CONTEXT.str_index_of(
                &args.ast::<PyAstString>(py, 0)?,
                &args.ast::<PyAstString>(py, 1)?,
                &args.ast::<BV>(py, 2)?,
            )?,
            "StrToBV" => GLOBAL_CONTEXT.str_to_bv(&args.ast::<PyAstString>(py, 0)?)?,
            "If" => GLOBAL_CONTEXT.ite(
                &args.ast::<Bool>(py, 0)?,
                &args.ast::<BV>(py, 1)?,
                &args.ast::<BV>(py, 2)?,
            )?,
            _ => return Err(ClaripyError::InvalidOperation(op.to_string())),
        };

        let inner_with_annotations = if let Some(annots) = annotations {
            let annots = annots
                .iter()
                .map(PyAnnotation::to_annotation)
                .collect::<Result<Vec<_>, _>>()?;
            GLOBAL_CONTEXT.annotate(&inner, annots)?
        } else {
            inner
        };

        // `__new__` reconstructs a node from (op, args, annotations) verbatim,
        // without simplifying (e.g. when unpickling).
        Ok(BV::new(py, &inner_with_annotations)?.unbind())
    }

    pub fn size(&self) -> usize {
        self.inner.size() as usize
    }

    pub fn __len__(&self) -> usize {
        self.size()
    }

    #[getter]
    pub fn length(&self) -> usize {
        self.size()
    }

    #[getter(concrete_value)]
    fn py_concrete_value<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        self.map_concrete(|bv| bitvec_to_int(py, bv))?.transpose()
    }

    pub fn __getitem__<'py>(
        self_: Bound<'py, BV>,
        range: Bound<'py, PyAny>,
    ) -> Result<Bound<'py, BV>, ClaripyError> {
        if let Ok(slice) = range.cast::<PySlice>() {
            if slice.step()?.is_some() {
                return Err(ClaripyError::InvalidOperation(
                    "slicing with step is not supported".to_string(),
                ));
            }

            let py = self_.py();
            let size = self_.get().size() as isize;

            // We use weird backwards SMTLIB indexing rules that are not python
            // rules. These conditions should fix it up to make the default
            // values correct
            let mut start = slice.start()?.unwrap_or(size - 1);
            let mut stop = slice.stop()?.unwrap_or(0);

            if start < 0 {
                start += size;
            }
            if stop < 0 {
                stop += size;
            }

            // Validate extract bounds
            if start < 0 || stop < 0 {
                return Err(ClaripyError::InvalidExtractBounds {
                    upper: start.max(0) as u32,
                    lower: stop.max(0) as u32,
                    length: size as u32,
                });
            }
            if stop > start {
                return Err(ClaripyError::InvalidExtractBounds {
                    upper: start as u32,
                    lower: stop as u32,
                    length: size as u32,
                });
            }
            if start >= size {
                return Err(ClaripyError::InvalidExtractBounds {
                    upper: start as u32,
                    lower: stop as u32,
                    length: size as u32,
                });
            }

            self_.get().slice_bits(py, start as u32, stop as u32)
        } else if let Ok(int_val) = range.extract::<u32>() {
            let size = self_.get().size() as u32;
            if int_val >= size {
                return Err(ClaripyError::InvalidExtractBounds {
                    upper: int_val,
                    lower: int_val,
                    length: size,
                });
            }
            Extract(self_.py(), int_val, int_val, self_)
        } else {
            Err(ClaripyError::FailedToExtractArg(range.unbind()))
        }
    }

    pub fn raw_to_bv(self_: Bound<'_, BV>) -> Result<Bound<'_, BV>, ClaripyError> {
        Ok(self_)
    }

    pub fn raw_to_fp(self_: Bound<'_, BV>) -> Result<Bound<'_, FP>, ClaripyError> {
        let ctx = self_.get().inner.context();
        match self_.get().size() {
            32 => Ok(FP::new(
                self_.py(),
                &ctx.bv_to_fp(&self_.get().inner, FSort::f32())?,
            )?),
            64 => Ok(FP::new(
                self_.py(),
                &ctx.bv_to_fp(&self_.get().inner, FSort::f64())?,
            )?),
            _ => Err(ClaripyError::InvalidOperation(
                "Cannot convert BV to FP".to_string(),
            )),
        }
    }

    pub fn to_bv(self_: Bound<'_, BV>) -> Result<Bound<'_, BV>, ClaripyError> {
        Ok(self_)
    }

    #[pyo3(signature = (sort = None, signed = true, rm = None))]
    pub fn val_to_fp<'py>(
        self_: Bound<'py, BV>,
        sort: Option<PyFSort>,
        signed: bool,
        rm: Option<PyRM>,
    ) -> Result<Bound<'py, FP>, ClaripyError> {
        let sort = sort.unwrap_or_else(|| {
            PyFSort::from_size(self_.get().size() as u32)
                .expect("Failed to create FSort from BV size")
        });
        let rm = rm.unwrap_or_default();

        if signed {
            FP::new(
                self_.py(),
                &GLOBAL_CONTEXT
                    .bv_to_fp_signed(&self_.get().inner, sort, rm)?
                    .simplify()?,
            )
        } else {
            FP::new(
                self_.py(),
                &GLOBAL_CONTEXT
                    .bv_to_fp_unsigned(&self_.get().inner, sort, rm)?
                    .simplify()?,
            )
        }
    }

    pub fn __add__<'py>(
        &self,
        py: Python<'py>,
        other: CoerceBV,
    ) -> Result<Bound<'py, BV>, ClaripyError> {
        self.binary_op(py, other, |x, y| x + y, |a, b| GLOBAL_CONTEXT.add(a, b))
    }

    pub fn __radd__<'py>(
        &self,
        py: Python<'py>,
        other: CoerceBV,
    ) -> Result<Bound<'py, BV>, ClaripyError> {
        self.__add__(py, other)
    }

    pub fn __sub__<'py>(
        &self,
        py: Python<'py>,
        other: CoerceBV,
    ) -> Result<Bound<'py, BV>, ClaripyError> {
        self.binary_op(py, other, |x, y| x - y, |a, b| GLOBAL_CONTEXT.sub(a, b))
    }

    pub fn __rsub__<'py>(
        &self,
        py: Python<'py>,
        other: CoerceBV,
    ) -> Result<Bound<'py, BV>, ClaripyError> {
        self.binary_op(py, other, |x, y| y - x, |a, b| GLOBAL_CONTEXT.sub(b, a))
    }

    pub fn __mul__<'py>(
        &self,
        py: Python<'py>,
        other: CoerceBV,
    ) -> Result<Bound<'py, BV>, ClaripyError> {
        self.binary_op(py, other, |x, y| x * y, |a, b| GLOBAL_CONTEXT.mul(a, b))
    }

    pub fn __rmul__<'py>(
        &self,
        py: Python<'py>,
        other: CoerceBV,
    ) -> Result<Bound<'py, BV>, ClaripyError> {
        self.__mul__(py, other)
    }

    pub fn __truediv__<'py>(
        &self,
        py: Python<'py>,
        other: CoerceBV,
    ) -> Result<Bound<'py, BV>, ClaripyError> {
        self.binary_op(py, other, |x, y| x / y, |a, b| GLOBAL_CONTEXT.udiv(a, b))
    }

    pub fn __rtruediv__<'py>(
        &self,
        py: Python<'py>,
        other: CoerceBV,
    ) -> Result<Bound<'py, BV>, ClaripyError> {
        self.binary_op(py, other, |x, y| y / x, |a, b| GLOBAL_CONTEXT.udiv(b, a))
    }

    pub fn __floordiv__<'py>(
        &self,
        py: Python<'py>,
        other: CoerceBV,
    ) -> Result<Bound<'py, BV>, ClaripyError> {
        self.__truediv__(py, other)
    }

    pub fn __rfloordiv__<'py>(
        &self,
        py: Python<'py>,
        other: CoerceBV,
    ) -> Result<Bound<'py, BV>, ClaripyError> {
        self.__rtruediv__(py, other)
    }

    pub fn __mod__<'py>(
        &self,
        py: Python<'py>,
        other: CoerceBV,
    ) -> Result<Bound<'py, BV>, ClaripyError> {
        self.binary_op(
            py,
            other,
            |x, y| Ok(x.urem(&y)),
            |a, b| GLOBAL_CONTEXT.urem(a, b),
        )
    }

    pub fn __rmod__<'py>(
        &self,
        py: Python<'py>,
        other: CoerceBV,
    ) -> Result<Bound<'py, BV>, ClaripyError> {
        self.binary_op(
            py,
            other,
            |x, y| Ok(y.urem(&x)),
            |a, b| GLOBAL_CONTEXT.urem(b, a),
        )
    }

    pub fn SDiv<'py>(
        &self,
        py: Python<'py>,
        other: CoerceBV,
    ) -> Result<Bound<'py, BV>, ClaripyError> {
        BV::new(
            py,
            &GLOBAL_CONTEXT
                .sdiv(&self.inner, &other.unpack_like(&self.inner)?)?
                .simplify_ext(true, true)?,
        )
    }

    pub fn SMod<'py>(
        &self,
        py: Python<'py>,
        other: CoerceBV,
    ) -> Result<Bound<'py, BV>, ClaripyError> {
        BV::new(
            py,
            &GLOBAL_CONTEXT
                .srem(&self.inner, &other.unpack_like(&self.inner)?)?
                .simplify_ext(true, true)?,
        )
    }

    pub fn __and__<'py>(
        &self,
        py: Python<'py>,
        other: CoerceBV,
    ) -> Result<Bound<'py, BV>, ClaripyError> {
        self.binary_op(py, other, |x, y| x & y, |a, b| GLOBAL_CONTEXT.and2(a, b))
    }

    pub fn __rand__<'py>(
        &self,
        py: Python<'py>,
        other: CoerceBV,
    ) -> Result<Bound<'py, BV>, ClaripyError> {
        self.__and__(py, other)
    }

    pub fn __or__<'py>(
        &self,
        py: Python<'py>,
        other: CoerceBV,
    ) -> Result<Bound<'py, BV>, ClaripyError> {
        self.binary_op(py, other, |x, y| x | y, |a, b| GLOBAL_CONTEXT.or2(a, b))
    }

    pub fn __ror__<'py>(
        &self,
        py: Python<'py>,
        other: CoerceBV,
    ) -> Result<Bound<'py, BV>, ClaripyError> {
        self.__or__(py, other)
    }

    pub fn __xor__<'py>(
        &self,
        py: Python<'py>,
        other: CoerceBV,
    ) -> Result<Bound<'py, BV>, ClaripyError> {
        self.binary_op(py, other, |x, y| x ^ y, |a, b| GLOBAL_CONTEXT.xor2(a, b))
    }

    pub fn __rxor__<'py>(
        &self,
        py: Python<'py>,
        other: CoerceBV,
    ) -> Result<Bound<'py, BV>, ClaripyError> {
        self.__xor__(py, other)
    }

    pub fn __lshift__<'py>(
        &self,
        py: Python<'py>,
        other: CoerceBV,
    ) -> Result<Bound<'py, BV>, ClaripyError> {
        self.binary_op(
            py,
            other,
            |x, y| x << y.to_shift_amount(),
            |a, b| GLOBAL_CONTEXT.shl(a, b),
        )
    }

    pub fn __rlshift__<'py>(
        &self,
        py: Python<'py>,
        other: CoerceBV,
    ) -> Result<Bound<'py, BV>, ClaripyError> {
        self.binary_op(
            py,
            other,
            |y, x| x << y.to_shift_amount(),
            |a, b| GLOBAL_CONTEXT.shl(b, a),
        )
    }

    pub fn __rshift__<'py>(
        &self,
        py: Python<'py>,
        other: CoerceBV,
    ) -> Result<Bound<'py, BV>, ClaripyError> {
        self.binary_op(
            py,
            other,
            |x, y| x.arithmetic_shr(y.to_shift_amount()),
            |a, b| GLOBAL_CONTEXT.ashr(a, b),
        )
    }

    pub fn __rrshift__<'py>(
        &self,
        py: Python<'py>,
        other: CoerceBV,
    ) -> Result<Bound<'py, BV>, ClaripyError> {
        self.binary_op(
            py,
            other,
            |y, x| x.arithmetic_shr(y.to_shift_amount()),
            |a, b| GLOBAL_CONTEXT.ashr(b, a),
        )
    }

    pub fn LShR<'py>(
        &self,
        py: Python<'py>,
        other: CoerceBV,
    ) -> Result<Bound<'py, BV>, ClaripyError> {
        self.binary_op(
            py,
            other,
            |x, y| x >> y.to_shift_amount(),
            |a, b| GLOBAL_CONTEXT.lshr(a, b),
        )
    }

    pub fn __neg__<'py>(&self, py: Python<'py>) -> Result<Bound<'py, BV>, ClaripyError> {
        self.unary_op(py, |x| -x, |a| GLOBAL_CONTEXT.neg(a))
    }

    pub fn __invert__<'py>(&self, py: Python<'py>) -> Result<Bound<'py, BV>, ClaripyError> {
        self.unary_op(py, |x| !x, |a| GLOBAL_CONTEXT.not(a))
    }

    pub fn __pos__(self_: Bound<BV>) -> Result<Bound<BV>, ClaripyError> {
        Ok(self_)
    }

    pub fn __eq__<'py>(
        &self,
        py: Python<'py>,
        other: CoerceBV,
    ) -> Result<Bound<'py, Bool>, ClaripyError> {
        self.compare(py, other, Comparison::Eq)
    }

    pub fn __ne__<'py>(
        &self,
        py: Python<'py>,
        other: CoerceBV,
    ) -> Result<Bound<'py, Bool>, ClaripyError> {
        self.compare(py, other, Comparison::Ne)
    }

    // `Base` defines `__hash__`, but Python makes a class unhashable if it
    // defines `__eq__` without its own `__hash__`, so it must be repeated here.
    pub fn __hash__(&self) -> usize {
        self.inner.hash() as usize
    }

    pub fn __lt__<'py>(
        &self,
        py: Python<'py>,
        other: CoerceBV,
    ) -> Result<Bound<'py, Bool>, ClaripyError> {
        self.compare(py, other, Comparison::Ult)
    }

    pub fn __le__<'py>(
        &self,
        py: Python<'py>,
        other: CoerceBV,
    ) -> Result<Bound<'py, Bool>, ClaripyError> {
        self.compare(py, other, Comparison::Ule)
    }

    pub fn __gt__<'py>(
        &self,
        py: Python<'py>,
        other: CoerceBV,
    ) -> Result<Bound<'py, Bool>, ClaripyError> {
        self.compare(py, other, Comparison::Ugt)
    }

    pub fn __ge__<'py>(
        &self,
        py: Python<'py>,
        other: CoerceBV,
    ) -> Result<Bound<'py, Bool>, ClaripyError> {
        self.compare(py, other, Comparison::Uge)
    }

    pub fn ULT<'py>(
        &self,
        py: Python<'py>,
        other: CoerceBV,
    ) -> Result<Bound<'py, Bool>, ClaripyError> {
        self.__lt__(py, other)
    }

    pub fn ULE<'py>(
        &self,
        py: Python<'py>,
        other: CoerceBV,
    ) -> Result<Bound<'py, Bool>, ClaripyError> {
        self.__le__(py, other)
    }

    pub fn UGT<'py>(
        &self,
        py: Python<'py>,
        other: CoerceBV,
    ) -> Result<Bound<'py, Bool>, ClaripyError> {
        self.__gt__(py, other)
    }

    pub fn UGE<'py>(
        &self,
        py: Python<'py>,
        other: CoerceBV,
    ) -> Result<Bound<'py, Bool>, ClaripyError> {
        self.__ge__(py, other)
    }

    pub fn SLT<'py>(
        &self,
        py: Python<'py>,
        other: CoerceBV,
    ) -> Result<Bound<'py, Bool>, ClaripyError> {
        self.compare(py, other, Comparison::Slt)
    }

    pub fn SLE<'py>(
        &self,
        py: Python<'py>,
        other: CoerceBV,
    ) -> Result<Bound<'py, Bool>, ClaripyError> {
        self.compare(py, other, Comparison::Sle)
    }

    pub fn SGT<'py>(
        &self,
        py: Python<'py>,
        other: CoerceBV,
    ) -> Result<Bound<'py, Bool>, ClaripyError> {
        self.compare(py, other, Comparison::Sgt)
    }

    pub fn SGE<'py>(
        &self,
        py: Python<'py>,
        other: CoerceBV,
    ) -> Result<Bound<'py, Bool>, ClaripyError> {
        self.compare(py, other, Comparison::Sge)
    }

    /// Count leading or trailing zeros as a BV of the same width. Match the
    /// nested If order used by VEX, including the result for a zero input.
    fn _count_zeros<'py>(
        &self,
        py: Python<'py>,
        leading: bool,
    ) -> Result<Bound<'py, BV>, ClaripyError> {
        let ctx = &*GLOBAL_CONTEXT;
        let width = self.inner.size();
        if let AstOp::BVV(value) = self.inner.op()
            && self.inner.annotations().is_empty()
        {
            let count = if leading {
                value.leading_zeros()
            } else {
                value.trailing_zeros()
            };
            return BV::new(py, &ctx.bvv(BitVec::from((count as u64, width)))?);
        }
        // Preserve simplification and annotation propagation at each step,
        // but only allocate a Python wrapper for the completed expression.
        let one = ctx.bvv(BitVec::from((1, 1)))?;
        let mut result = ctx.bvv(BitVec::from((width as u64, width)))?;
        for i in 0..width {
            let count = width - 1 - i;
            let index = if leading { i } else { count };
            let bit = self.extract_bits(index, index)?;
            let test = ctx.eq_(bit, &one)?.simplify()?;
            let n = ctx.bvv(BitVec::from((count as u64, width)))?;
            result = ctx.ite(test, n, result)?.simplify_ext(true, true)?;
        }
        BV::new(py, &result)
    }

    /// Population count. Preserve operand order and annotation propagation.
    fn _count_ones<'py>(&self, py: Python<'py>) -> Result<Bound<'py, BV>, ClaripyError> {
        let ctx = &*GLOBAL_CONTEXT;
        let width = self.inner.size();
        if let AstOp::BVV(value) = self.inner.op()
            && self.inner.annotations().is_empty()
        {
            let count = value.count_ones() as u64;
            return BV::new(py, &ctx.bvv(BitVec::from((count, width)))?);
        }
        if matches!(self.inner.op(), AstOp::BVS(..))
            && width > 1
            && self.inner.annotations().is_empty()
        {
            // Distinct bits of a plain symbol cannot fold or cancel. Form the
            // same flat sum once instead of simplifying every growing prefix.
            let mut terms = Vec::with_capacity(width as usize);
            for index in 0..width {
                let bit = self.extract_bits(index, index)?;
                terms.push(ctx.zero_ext(bit, width - 1)?.simplify_ext(true, true)?);
            }
            return BV::new(py, &ctx.add_many(terms)?.simplify_ext(true, true)?);
        }
        let mut result = ctx.bvv(BitVec::from((0, width)))?;
        for index in 0..width {
            let bit = self.extract_bits(index, index)?;
            let extended = ctx.zero_ext(bit, width - 1)?.simplify_ext(true, true)?;
            result = ctx.add(result, extended)?.simplify_ext(true, true)?;
        }
        BV::new(py, &result)
    }

    pub fn Extract<'py>(
        &self,
        py: Python<'py>,
        upper_bound: u32,
        lower_bound: u32,
    ) -> Result<Bound<'py, BV>, ClaripyError> {
        BV::new(py, &self.extract_bits(upper_bound, lower_bound)?)
    }

    #[pyo3(signature = (*args))]
    pub fn concat<'py>(
        self_: Bound<'py, BV>,
        py: Python<'py>,
        args: Vec<CoerceBV>,
    ) -> Result<Bound<'py, BV>, ClaripyError> {
        Concat(py, once(self_.into()).chain(args).collect())
    }

    pub fn zero_extend<'py>(
        &self,
        py: Python<'py>,
        amount: u32,
    ) -> Result<Bound<'py, BV>, ClaripyError> {
        BV::new(py, &self.extend_bits(amount, false)?)
    }

    pub fn sign_extend<'py>(
        &self,
        py: Python<'py>,
        amount: u32,
    ) -> Result<Bound<'py, BV>, ClaripyError> {
        BV::new(py, &self.extend_bits(amount, true)?)
    }

    #[getter]
    pub fn reversed<'py>(&self, py: Python<'py>) -> Result<Bound<'py, BV>, ClaripyError> {
        BV::new(
            py,
            &GLOBAL_CONTEXT
                .byte_reverse(&self.inner)?
                .simplify_ext(true, true)?,
        )
    }

    pub fn get_bytes<'py>(
        self_: Bound<'py, BV>,
        py: Python<'py>,
        index: u32,
        size: u32,
    ) -> Result<Bound<'py, BV>, ClaripyError> {
        // Calculate pos
        let bv_size = self_.get().size() as i32;
        let pos = (bv_size + 7) / 8 - 1 - index as i32;

        // Check if pos is negative
        if pos < 0 {
            return Err(PyValueError::new_err(format!(
                "Incorrect index {}. Your index must be between 0 and {}.",
                index,
                bv_size / 8 - 1
            ))
            .into());
        }

        // Handle size = 0
        if size == 0 {
            let a = GLOBAL_CONTEXT
                .bvv(BitVec::from((BigUint::from(0u32), 0)))
                .map_err(ClaripyError::from)?;
            return BV::new(py, &a);
        }

        // Check if index + size is too large (exceeds the number of bytes in the bitvector)
        let bv_bytes = (bv_size + 7) / 8;

        // Special case: if index is 0 and size is too large, we should just return the first byte
        if index == 0 && size > bv_bytes as u32 {
            // Extract the first byte - for a 32-bit value, we want to extract bits 31:24
            let upper = bv_size - 1;
            let lower = std::cmp::max(0, bv_size - 8);
            let extracted = Extract(py, upper as u32, lower as u32, self_)?;

            // If the bitvector is concrete, we can create a BVV with the actual value
            if let Some(concrete_value) = extracted.get().concrete_value()? {
                // Create a BVV with the concrete value
                let result_size = extracted.get().size() as u32;
                let a = GLOBAL_CONTEXT
                    .bvv(BitVec::from((concrete_value, result_size)))
                    .map_err(ClaripyError::from)?;
                return BV::new(py, &a);
            }

            return Ok(extracted);
        }

        // For other cases where index + size is too large, raise an error
        if index + size > bv_bytes as u32 && pos - size as i32 + 1 < 0 && index > 0 {
            // This should raise a ClaripyOperationError
            return Err(ClaripyError::InvalidOperation(format!(
                "Index {index} + size {size} exceeds the number of bytes in the bitvector ({bv_bytes})"
            )));
        }

        // Calculate upper and lower bounds for extraction
        let upper = std::cmp::min(pos * 8 + 7, bv_size - 1) as u32;
        let lower = std::cmp::max(0, (pos - size as i32 + 1) * 8) as u32;

        // If size is larger than the number of bytes in the bitvector but doesn't exceed the bounds,
        // we need to handle it specially
        if size as i32 > bv_bytes && pos >= size as i32 - 1 {
            // In this case, we should just return the first byte
            let extracted = Extract(py, upper, std::cmp::max(0, bv_size - 8) as u32, self_)?;

            // If the bitvector is concrete, we can create a BVV with the actual value
            if let Some(concrete_value) = extracted.get().concrete_value()? {
                // Create a BVV with the concrete value
                let result_size = extracted.get().size() as u32;
                let a = GLOBAL_CONTEXT
                    .bvv(BitVec::from((concrete_value, result_size)))
                    .map_err(ClaripyError::from)?;
                return BV::new(py, &a);
            }

            return Ok(extracted);
        }

        // Extract the bytes
        let extracted = Extract(py, upper, lower, self_)?;

        // Zero-extend if needed
        let extracted_size = extracted.get().size() as u32;
        let final_size = if !extracted_size.is_multiple_of(8) {
            let extend_amount = 8 - extracted_size % 8;
            extracted.get().zero_extend(py, extend_amount)?
        } else {
            extracted
        };

        // If the bitvector is concrete, we can create a BVV with the actual value
        if let Some(concrete_value) = final_size.get().concrete_value()? {
            // Create a BVV with the concrete value
            let result_size = final_size.get().size() as u32;
            let a = GLOBAL_CONTEXT
                .bvv(BitVec::from((concrete_value, result_size)))
                .map_err(ClaripyError::from)?;
            return BV::new(py, &a);
        }

        Ok(final_size)
    }

    pub fn get_byte<'py>(
        self_: Bound<'py, BV>,
        py: Python<'py>,
        index: u32,
    ) -> Result<Bound<'py, BV>, ClaripyError> {
        BV::get_bytes(self_, py, index, 1)
    }

    pub fn chop<'py>(
        self_: Bound<'py, BV>,
        py: Python<'py>,
        bits: u32,
    ) -> Result<Vec<Bound<'py, BV>>, ClaripyError> {
        let inner = &self_.get().inner;
        // Splitting an array of plain leaves back into its elements needs
        // neither temporary Extract nodes nor annotation propagation.
        if let AstOp::Concat(args) = inner.op()
            && inner.annotations().is_empty()
            && args
                .iter()
                .all(|a| a.is_leaf() && a.size() == bits && a.annotations().is_empty())
        {
            return args.iter().map(|a| BV::new(py, a)).collect();
        }

        inner
            .chop(bits)?
            .into_iter()
            .map(|r| BV::new(py, &r.simplify_ext(true, true)?))
            .collect()
    }

    // VSA Ops

    #[pyo3(signature = (*others))]
    pub fn union<'py>(
        self_: Bound<'py, BV>,
        py: Python<'py>,
        others: Vec<CoerceBV>,
    ) -> Result<Bound<'py, BV>, ClaripyError> {
        union(py, once(self_.into()).chain(others).collect())
    }

    #[pyo3(signature = (*others))]
    pub fn intersection<'py>(
        self_: Bound<'py, BV>,
        py: Python<'py>,
        others: Vec<CoerceBV>,
    ) -> Result<Bound<'py, BV>, ClaripyError> {
        intersection(py, once(self_.into()).chain(others).collect())
    }

    pub fn widen<'py>(
        &self,
        py: Python<'py>,
        other: CoerceBV,
    ) -> Result<Bound<'py, BV>, ClaripyError> {
        BV::new(
            py,
            &GLOBAL_CONTEXT
                .widen(&self.inner, &other.unpack_like(&self.inner)?)?
                .simplify_ext(true, true)?,
        )
    }
}

#[pyfunction(signature = (name, size, explicit_name = false))]
pub fn BVS(
    py: Python<'_>,
    name: NameString,
    size: u32,
    explicit_name: bool,
) -> Result<Bound<'_, BV>, ClaripyError> {
    let mut name: String = name.into();
    if !explicit_name {
        let counter = BVS_COUNTER.fetch_add(1, Ordering::Relaxed);
        name = format!("{name}_{counter}_{size}");
    }
    BV::new_with_name(py, &GLOBAL_CONTEXT.bvs(&name, size)?, Some(name))
}

#[pyfunction(signature = (value, size = None))]
pub fn BVV<'py>(
    py: Python<'py>,
    value: Bound<PyAny>,
    size: Option<u32>,
) -> Result<Bound<'py, BV>, PyErr> {
    if let Some(bits) = size
        && let Ok(n) = value.cast_exact::<PyInt>()
    {
        let a = GLOBAL_CONTEXT
            .bvv(super::coerce::int_to_bv(n, bits)?)
            .map_err(ClaripyError::from)?;
        return Ok(BV::new(py, &a)?);
    }
    if let Ok(bytes) = value.cast_exact::<PyBytes>() {
        return bvv_bytes(py, bytes.as_bytes(), size, false);
    }
    if let Some(bytes) = super::coerce::byte_view(&value)? {
        return bvv_bytes(py, &bytes, size, false);
    }
    if let Ok(int_val) = value.extract::<BigUint>() {
        let size = size.ok_or_else(|| PyValueError::new_err("size must be specified"))?;
        let a = GLOBAL_CONTEXT
            .bvv(BitVec::from((int_val, size)))
            .map_err(ClaripyError::from)?;
        return Ok(BV::new(py, &a)?);
    }
    if let Ok(int_val) = value.extract::<BigInt>() {
        let size = size.ok_or_else(|| PyValueError::new_err("size must be specified"))?;
        let a = GLOBAL_CONTEXT
            .bvv(BitVec::from((int_val, size)))
            .map_err(ClaripyError::from)?;
        return Ok(BV::new(py, &a)?);
    }
    if let Ok(bytes) = value.extract::<Vec<u8>>() {
        return bvv_bytes(py, &bytes, size, false);
    }
    if let Ok(text) = value.extract::<&str>() {
        return bvv_bytes(py, text.as_bytes(), size, true);
    }
    Err(PyErr::new::<PyTypeError, _>(
        "BVV value must be a int, bytes, or str",
    ))
}

fn bvv_bytes<'py>(
    py: Python<'py>,
    bytes: &[u8],
    size: Option<u32>,
    string: bool,
) -> PyResult<Bound<'py, BV>> {
    if string {
        log::warn!("string value passed to BVV, assuming utf-8/big-endian");
    } else {
        log::warn!("bytes value passed to BVV, assuming big-endian");
    }
    if size.is_some() {
        let kind = if string { "string" } else { "bytes" };
        log::warn!("BVV size specified with {kind}, value will be ignored");
    }
    let value = BitVec::from_be_bytes(bytes).map_err(ClaripyError::from)?;
    let ast = GLOBAL_CONTEXT.bvv(value).map_err(ClaripyError::from)?;
    Ok(BV::new(py, &ast)?)
}

macro_rules! binop {
    ($name:ident, $context_method:ident, $ret:ty) => {
        #[pyfunction]
        pub fn $name<'py>(
            py: Python<'py>,
            lhs: CoerceBV,
            rhs: CoerceBV,
        ) -> Result<Bound<'py, $ret>, ClaripyError> {
            let (elhs, erhs) = CoerceBV::unpack_pair(&lhs, &rhs)?;
            <$ret>::new(
                py,
                &GLOBAL_CONTEXT
                    .$context_method(&elhs, &erhs)?
                    .simplify_ext(true, true)?,
            )
        }
    };
}

macro_rules! nary_op {
    ($name:ident, $context_method:ident) => {
        #[pyfunction(signature = (lhs, rhs, *rest))]
        pub fn $name<'py>(
            py: Python<'py>,
            lhs: CoerceBV,
            rhs: CoerceBV,
            rest: Vec<CoerceBV>,
        ) -> Result<Bound<'py, BV>, ClaripyError> {
            let (elhs, erhs) = CoerceBV::unpack_pair(&lhs, &rhs)?;
            let rest = rest
                .iter()
                .map(|arg| arg.unpack_like(&elhs))
                .collect::<Result<Vec<_>, _>>()?;
            let args = [elhs, erhs].into_iter().chain(rest);
            BV::new(
                py,
                &GLOBAL_CONTEXT
                    .$context_method(args)?
                    .simplify_ext(true, true)?,
            )
        }
    };
}

nary_op!(Add, add_many);
nary_op!(Mul, mul_many);

#[pyfunction(signature = (lhs, rhs, *rest))]
pub fn Sub<'py>(
    py: Python<'py>,
    lhs: CoerceBV,
    rhs: CoerceBV,
    rest: Vec<CoerceBV>,
) -> Result<Bound<'py, BV>, ClaripyError> {
    let (elhs, erhs) = CoerceBV::unpack_pair(&lhs, &rhs)?;
    let mut acc = GLOBAL_CONTEXT.sub(&elhs, &erhs)?;
    for arg in &rest {
        acc = GLOBAL_CONTEXT.sub(&acc, &arg.unpack_like(&elhs)?)?;
    }
    BV::new(py, &acc.simplify_ext(true, true)?)
}

binop!(UDiv, udiv, BV);
binop!(SDiv, sdiv, BV);
binop!(UMod, urem, BV);
binop!(SMod, srem, BV);
// As for the operators, but resolve both arguments together so the
// module functions retain their integer coercions and width errors.
macro_rules! shift_op {
    ($name:ident, $method:ident, $fold:expr) => {
        #[pyfunction]
        pub fn $name<'py>(
            py: Python<'py>,
            lhs: CoerceBV,
            rhs: CoerceBV,
        ) -> Result<Bound<'py, BV>, ClaripyError> {
            let (value, amount) = CoerceBV::unpack_pair(&lhs, &rhs)?;
            BV::binary_terms(py, &value, &amount, $fold, |a, b| {
                GLOBAL_CONTEXT.$method(a, b)
            })
        }
    };
}

shift_op!(ShL, shl, |x, y| x << y.to_shift_amount());
shift_op!(LShR, lshr, |x, y| x >> y.to_shift_amount());
shift_op!(AShR, ashr, |x, y| x.arithmetic_shr(y.to_shift_amount()));
binop!(RotateLeft, rotate_left, BV);
binop!(RotateRight, rotate_right, BV);

#[pyfunction(signature = (*args))]
pub fn Concat<'py>(py: Python<'py>, args: Vec<CoerceBV>) -> Result<Bound<'py, BV>, ClaripyError> {
    let unpacked = CoerceBV::unpack_vec_mismatch(&args)?;
    if unpacked.is_empty() {
        return Err(ClaripyError::MissingArgIndex(0));
    }
    let result = GLOBAL_CONTEXT.concat(unpacked)?;
    BV::new(py, &result.simplify_ext(true, true)?)
}

#[pyfunction]
pub fn Extract<'py>(
    py: Python<'py>,
    upper: u32,
    lower: u32,
    base: Bound<'py, BV>,
) -> Result<Bound<'py, BV>, ClaripyError> {
    let size = base.get().size() as u32;

    // Validate extract bounds
    if lower > upper {
        return Err(ClaripyError::InvalidOperation(
            "Extract low must be <= high".to_string(),
        ));
    }
    if upper >= size {
        return Err(ClaripyError::InvalidOperation(format!(
            "Extract bound ({upper}) must be less than BV size ({size})"
        )));
    }

    base.get().Extract(py, upper, lower)
}

#[pyfunction]
pub fn ZeroExt<'py>(
    py: Python<'py>,
    amount: u32,
    base: Bound<'py, BV>,
) -> Result<Bound<'py, BV>, ClaripyError> {
    base.get().zero_extend(py, amount)
}

#[pyfunction]
pub fn SignExt<'py>(
    py: Python<'py>,
    amount: u32,
    base: Bound<'py, BV>,
) -> Result<Bound<'py, BV>, ClaripyError> {
    base.get().sign_extend(py, amount)
}

#[pyfunction]
pub fn Reverse<'py>(py: Python<'py>, base: Bound<'py, BV>) -> Result<Bound<'py, BV>, ClaripyError> {
    BV::new(
        py,
        &GLOBAL_CONTEXT
            .byte_reverse(&base.get().inner)?
            .simplify_ext(true, true)?,
    )
}

macro_rules! comparison {
    ($name:ident, $op:ident) => {
        #[pyfunction]
        pub fn $name<'py>(
            py: Python<'py>,
            lhs: CoerceBV,
            rhs: CoerceBV,
        ) -> Result<Bound<'py, Bool>, ClaripyError> {
            let (lhs, rhs) = CoerceBV::unpack_pair(&lhs, &rhs)?;
            Comparison::$op.apply(py, &lhs, &rhs, true)
        }
    };
}

comparison!(ULT, Ult);
comparison!(ULE, Ule);
comparison!(UGT, Ugt);
comparison!(UGE, Uge);
comparison!(SLT, Slt);
comparison!(SLE, Sle);
comparison!(SGT, Sgt);
comparison!(SGE, Sge);
comparison!(Eq_, Eq);
comparison!(Neq, Ne);

// VSA Stuff

#[pyfunction]
pub fn SI(
    py: Python<'_>,
    bits: u32,
    stride: BigUint,
    lower_bound: BigInt,
    upper_bound: BigInt,
) -> Result<Bound<'_, BV>, ClaripyError> {
    // Convert potentially negative bounds to unsigned values in the bitvector's domain
    let modulus = BigInt::from(1) << bits;
    let lower_bound = if lower_bound.sign() == Sign::Minus {
        lower_bound + modulus.clone()
    } else {
        lower_bound
    }
    .to_biguint()
    .expect("lower_bound conversion failed");

    let upper_bound = if upper_bound.sign() == Sign::Minus {
        upper_bound + modulus
    } else {
        upper_bound
    }
    .to_biguint()
    .expect("upper_bound conversion failed");

    BV::new(
        py,
        &GLOBAL_CONTEXT
            .si(bits, stride, lower_bound, upper_bound)?
            .simplify_ext(true, true)?,
    )
}

#[pyfunction]
pub fn ESI(py: Python<'_>, bits: u32) -> Result<Bound<'_, BV>, ClaripyError> {
    BV::new(py, &GLOBAL_CONTEXT.esi(bits)?)
}

#[pyfunction]
pub fn VS<'py>(
    py: Python<'py>,
    bits: u32,
    region_id: String,
    region_base_addr: BigUint,
    value: CoerceBV,
) -> Result<Bound<'py, BV>, ClaripyError> {
    let value = value.unpack(bits, false)?;
    BV::new(
        py,
        &GLOBAL_CONTEXT
            .annotate(
                &value,
                [Annotation::new(
                    AnnotationType::Region {
                        region_id,
                        region_base_addr,
                    },
                    false,
                    false,
                )],
            )?
            .simplify_ext(true, true)?,
    )
}

#[pyfunction(signature = (*args))]
pub fn union<'py>(py: Python<'py>, args: Vec<CoerceBV>) -> Result<Bound<'py, BV>, ClaripyError> {
    if args.is_empty() {
        return Err(ClaripyError::MissingArgIndex(0));
    }
    let unpacked = CoerceBV::unpack_many(&args)?;
    BV::new(
        py,
        &GLOBAL_CONTEXT.union(unpacked)?.simplify_ext(true, true)?,
    )
}

#[pyfunction(signature = (*args))]
pub fn intersection<'py>(
    py: Python<'py>,
    args: Vec<CoerceBV>,
) -> Result<Bound<'py, BV>, ClaripyError> {
    if args.is_empty() {
        return Err(ClaripyError::MissingArgIndex(0));
    }
    let unpacked = CoerceBV::unpack_many(&args)?;
    BV::new(
        py,
        &GLOBAL_CONTEXT
            .intersection(unpacked)?
            .simplify_ext(true, true)?,
    )
}

#[pyfunction]
pub fn widen<'py>(
    py: Python<'py>,
    lhs: CoerceBV,
    rhs: CoerceBV,
) -> Result<Bound<'py, BV>, ClaripyError> {
    let (elhs, erhs) = CoerceBV::unpack_pair(&lhs, &rhs)?;
    BV::new(
        py,
        &GLOBAL_CONTEXT
            .widen(&elhs, &erhs)?
            .simplify_ext(true, true)?,
    )
}

pub(crate) fn import(_: Python, m: &Bound<PyModule>) -> PyResult<()> {
    m.add_class::<BV>()?;

    add_pyfunctions!(
        m,
        BVS,
        BVV,
        not,
        and,
        or,
        xor,
        Add,
        Sub,
        Mul,
        UDiv,
        SDiv,
        UMod,
        SMod,
        ShL,
        LShR,
        AShR,
        RotateLeft,
        RotateRight,
        Concat,
        Extract,
        ZeroExt,
        SignExt,
        Reverse,
        ULT,
        ULE,
        UGT,
        UGE,
        SLT,
        SLE,
        SGT,
        SGE,
        Eq_,
        super::r#if,
        SI,
        ESI,
        VS,
        union,
        intersection,
        widen,
    );

    Ok(())
}
