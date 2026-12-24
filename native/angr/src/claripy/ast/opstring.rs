use pyo3::types::PyString;

use crate::claripy::prelude::*;

pub trait ToOpString {
    fn to_opstring(&self) -> &'static str;
    fn py_opstring<'py>(&self, py: Python<'py>) -> Bound<'py, PyString>;
}

// Keep a single spelling table for rendering, serialization and the Python
// getter. Each literal has its own PyO3 intern slot, shared by all ASTs.
macro_rules! op_names {
    ( $( $op:ident => $name:literal $( | $bool_name:literal )? ),* $(,)? ) => {
        impl ToOpString for AstRef<'static> {
            fn to_opstring(&self) -> &'static str {
                match self.op() {
                    $(
                        $(AstOp::$op(..) if self.ast_type().is_bool() => $bool_name,)?
                        AstOp::$op(..) => $name,
                    )*
                }
            }

            fn py_opstring<'py>(&self, py: Python<'py>) -> Bound<'py, PyString> {
                match self.op() {
                    $(
                        $(AstOp::$op(..) if self.ast_type().is_bool() => pyo3::intern!(py, $bool_name).clone(),)?
                        AstOp::$op(..) => pyo3::intern!(py, $name).clone(),
                    )*
                }
            }
        }
    };
}

op_names! {
    // Bitvector spelling followed by the boolean spelling, if different.
    Not => "__invert__" | "Not",
    And => "__and__" | "And",
    Or => "__or__" | "Or",
    Xor => "__xor__" | "Xor",
    ITE => "If",

    // Booleans
    BoolS => "BoolS",
    BoolV => "BoolV",
    Eq => "__eq__",
    Neq => "__ne__",
    ULT => "ULT",
    ULE => "ULE",
    UGT => "UGT",
    UGE => "UGE",
    SLT => "SLT",
    SLE => "SLE",
    SGT => "SGT",
    SGE => "SGE",
    FpEq => "fpEQ",
    FpLt => "fpLT",
    FpLeq => "fpLEQ",
    FpGt => "fpGT",
    FpGeq => "fpGEQ",
    FpIsNan => "fpIsNan",
    FpIsInf => "fpIsInf",
    StrContains => "StrContains",
    StrPrefixOf => "StrPrefixOf",
    StrSuffixOf => "StrSuffixOf",
    StrIsDigit => "StrIsDigit",

    // Bitvectors
    BVS => "BVS",
    BVV => "BVV",
    Neg => "__neg__",
    Add => "__add__",
    Sub => "__sub__",
    Mul => "__mul__",
    UDiv => "__floordiv__",
    SDiv => "SDiv",
    URem => "__mod__",
    SRem => "SMod",
    ShL => "__lshift__",
    LShR => "LShR",
    AShR => "__rshift__",
    RotateLeft => "RotateLeft",
    RotateRight => "RotateRight",
    ZeroExt => "ZeroExt",
    SignExt => "SignExt",
    Extract => "Extract",
    Concat => "Concat",
    ByteReverse => "Reverse",
    FpToIEEEBV => "fpToIEEEBV",
    FpToUBV => "fpToUBV",
    FpToSBV => "fpToSBV",
    StrLen => "StrLen",
    StrIndexOf => "StrIndexOf",
    StrToBV => "StrToBV",
    Union => "Union",
    Intersection => "Intersection",
    Widen => "Widen",

    // Floats
    FPS => "FPS",
    FPV => "FPV",
    FpNeg => "fpNeg",
    FpAbs => "fpAbs",
    FpAdd => "fpAdd",
    FpSub => "fpSub",
    FpMul => "fpMul",
    FpDiv => "fpDiv",
    FpSqrt => "fpSqrt",
    FpMin => "fpMin",
    FpMax => "fpMax",
    FpFma => "fpFMA",
    FpRoundToIntegral => "fpRoundToIntegral",
    FpToFp => "fpToFp",
    FpFP => "fpFP",
    BvToFp => "bvToFP",
    BvToFpSigned => "fpToFPSigned",
    BvToFpUnsigned => "fpToFPUnsigned",

    // Strings
    StringS => "StringS",
    StringV => "StringV",
    StrConcat => "StrConcat",
    StrSubstr => "StrSubstr",
    StrReplace => "StrReplace",
    BVToStr => "IntToStr",
}
