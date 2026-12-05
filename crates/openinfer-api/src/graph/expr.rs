//! Shape expressions over the framework's step symbols.
//!
//! A dimension is an integer, a symbol, or `+ - * //` of those (with parentheses). The symbols
//! are fixed by the framework because the executor binds them every step:
//! - `T`: tokens processed in this step
//! - `B`: sequences in this step
//! - `P`: vision patches processed in this step (vision encoder graphs)

use std::fmt;

/// A framework-defined step symbol.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Sym {
    T,
    B,
    P,
}

impl Sym {
    pub const ALL: [Sym; 3] = [Sym::T, Sym::B, Sym::P];

    pub const fn name(self) -> &'static str {
        match self {
            Sym::T => "T",
            Sym::B => "B",
            Sym::P => "P",
        }
    }
}

/// Values bound to the symbols for one evaluation (one step, the planning maximum, a bucket).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Bindings {
    pub t: Option<i64>,
    pub b: Option<i64>,
    pub p: Option<i64>,
}

impl Bindings {
    pub fn get(&self, s: Sym) -> Option<i64> {
        match s {
            Sym::T => self.t,
            Sym::B => self.b,
            Sym::P => self.p,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ExprError {
    #[error("cannot parse shape expression {text:?}: {message}")]
    Parse { text: String, message: String },
    #[error("symbol {0} is not bound")]
    Unbound(&'static str),
    #[error("division by zero in {0}")]
    DivByZero(String),
    #[error("integer overflow in {0}")]
    Overflow(String),
}

/// Binary operators of [`Expr`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    FloorDiv,
}

/// A parsed dimension expression.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Expr {
    Int(i64),
    Sym(Sym),
    Bin(BinOp, Box<Expr>, Box<Expr>),
}

impl Expr {
    pub fn parse(text: &str) -> Result<Expr, ExprError> {
        let mut p = Parser { text, pos: 0 };
        let e = p.sum()?;
        p.skip_ws();
        if p.pos != text.len() {
            return Err(p.error("unexpected trailing input"));
        }
        Ok(e)
    }

    /// Value under `b`. Fails on unbound symbols, division by zero and overflow.
    pub fn eval(&self, b: &Bindings) -> Result<i64, ExprError> {
        match self {
            Expr::Int(v) => Ok(*v),
            Expr::Sym(s) => b.get(*s).ok_or(ExprError::Unbound(s.name())),
            Expr::Bin(op, l, r) => {
                let (x, y) = (l.eval(b)?, r.eval(b)?);
                let v = match op {
                    BinOp::Add => x.checked_add(y),
                    BinOp::Sub => x.checked_sub(y),
                    BinOp::Mul => x.checked_mul(y),
                    BinOp::FloorDiv => {
                        if y == 0 {
                            return Err(ExprError::DivByZero(self.to_string()));
                        }
                        x.checked_div_euclid(y)
                    }
                };
                v.ok_or_else(|| ExprError::Overflow(self.to_string()))
            }
        }
    }

    /// Symbols the expression uses.
    pub fn symbols(&self) -> Vec<Sym> {
        let mut out = Vec::new();
        self.collect(&mut out);
        out.sort_unstable();
        out.dedup();
        out
    }

    fn collect(&self, out: &mut Vec<Sym>) {
        match self {
            Expr::Int(_) => {}
            Expr::Sym(s) => out.push(*s),
            Expr::Bin(_, l, r) => {
                l.collect(out);
                r.collect(out);
            }
        }
    }
}

impl fmt::Display for Expr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            // the grammar has no unary minus; i64::MIN has no positive counterpart
            Expr::Int(i64::MIN) => write!(f, "(0-{}-1)", i64::MAX),
            Expr::Int(v) if *v < 0 => write!(f, "(0-{})", -v),
            Expr::Int(v) => write!(f, "{v}"),
            Expr::Sym(s) => f.write_str(s.name()),
            Expr::Bin(op, l, r) => {
                let op = match op {
                    BinOp::Add => "+",
                    BinOp::Sub => "-",
                    BinOp::Mul => "*",
                    BinOp::FloorDiv => "//",
                };
                write!(f, "({l}{op}{r})")
            }
        }
    }
}

/// Recursive descent: sum := product (('+' | '-') product)*,
/// product := atom (('*' | '//') atom)*, atom := int | symbol | '(' sum ')'.
struct Parser<'a> {
    text: &'a str,
    pos: usize,
}

impl Parser<'_> {
    fn error(&self, message: &str) -> ExprError {
        ExprError::Parse { text: self.text.to_owned(), message: format!("{message} at offset {}", self.pos) }
    }

    fn skip_ws(&mut self) {
        while self.rest().starts_with(' ') {
            self.pos += 1;
        }
    }

    fn rest(&self) -> &str {
        &self.text[self.pos..]
    }

    fn eat(&mut self, tok: &str) -> bool {
        self.skip_ws();
        if self.rest().starts_with(tok) {
            self.pos += tok.len();
            true
        } else {
            false
        }
    }

    fn sum(&mut self) -> Result<Expr, ExprError> {
        let mut e = self.product()?;
        loop {
            let op = if self.eat("+") {
                BinOp::Add
            } else if self.eat("-") {
                BinOp::Sub
            } else {
                return Ok(e);
            };
            e = Expr::Bin(op, Box::new(e), Box::new(self.product()?));
        }
    }

    fn product(&mut self) -> Result<Expr, ExprError> {
        let mut e = self.atom()?;
        loop {
            let op = if self.eat("//") {
                BinOp::FloorDiv
            } else if self.eat("*") {
                BinOp::Mul
            } else {
                return Ok(e);
            };
            e = Expr::Bin(op, Box::new(e), Box::new(self.atom()?));
        }
    }

    fn atom(&mut self) -> Result<Expr, ExprError> {
        self.skip_ws();
        if self.eat("(") {
            let e = self.sum()?;
            if !self.eat(")") {
                return Err(self.error("expected ')'"));
            }
            return Ok(e);
        }
        let rest = self.rest();
        let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
        if digits > 0 {
            let v = rest[..digits].parse().map_err(|_| self.error("integer too large"))?;
            self.pos += digits;
            return Ok(Expr::Int(v));
        }
        let ident = rest.bytes().take_while(|c| c.is_ascii_alphanumeric() || *c == b'_').count();
        if ident > 0 {
            let name = &rest[..ident];
            let sym = Sym::ALL.into_iter().find(|s| s.name() == name).ok_or_else(|| {
                self.error(&format!("unknown symbol {name:?} (the framework defines T, B, P)"))
            })?;
            self.pos += ident;
            return Ok(Expr::Sym(sym));
        }
        Err(self.error("expected an integer, a symbol or '('"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn eval(text: &str, t: i64) -> i64 {
        Expr::parse(text).unwrap().eval(&Bindings { t: Some(t), b: Some(3), p: None }).unwrap()
    }

    #[test]
    fn precedence_and_parens() {
        assert_eq!(eval("2560", 0), 2560);
        assert_eq!(eval("T", 7), 7);
        assert_eq!(eval("T*2+1", 7), 15);
        assert_eq!(eval("1+T*2", 7), 15);
        assert_eq!(eval("(1+T)*2", 7), 16);
        assert_eq!(eval("T - B - 1", 10), 6); // left associative
        assert_eq!(eval("T//2*2", 7), 6);
        assert_eq!(eval(" ( T * B ) // 4 ", 7), 5);
    }

    #[test]
    fn display_roundtrip() {
        let e = Expr::parse("T*2+B//3").unwrap();
        assert_eq!(e.to_string(), "((T*2)+(B//3))");
        assert_eq!(Expr::parse(&e.to_string()).unwrap(), e);
        assert_eq!(e.symbols(), vec![Sym::T, Sym::B]);
    }

    #[test]
    fn negative_constants_roundtrip() {
        for v in [-3, i64::MIN] {
            let e = Expr::Bin(BinOp::Mul, Box::new(Expr::Sym(Sym::T)), Box::new(Expr::Int(v)));
            let back = Expr::parse(&e.to_string()).unwrap();
            let b = Bindings { t: Some(1), ..Default::default() };
            assert_eq!(back.eval(&b).unwrap(), v, "{e}");
        }
    }

    #[test]
    fn errors() {
        assert!(matches!(Expr::parse("X*2"), Err(ExprError::Parse { .. })));
        assert!(matches!(Expr::parse("T*"), Err(ExprError::Parse { .. })));
        assert!(matches!(Expr::parse("(T"), Err(ExprError::Parse { .. })));
        assert!(matches!(Expr::parse("T T"), Err(ExprError::Parse { .. })));
        assert!(matches!(Expr::parse("99999999999999999999"), Err(ExprError::Parse { .. })));
        let e = Expr::parse("P+1").unwrap();
        assert_eq!(e.eval(&Bindings::default()), Err(ExprError::Unbound("P")));
        let e = Expr::parse("T//(B-B)").unwrap();
        assert!(matches!(e.eval(&Bindings { t: Some(1), b: Some(2), p: None }), Err(ExprError::DivByZero(_))));
        let e = Expr::parse("T*T").unwrap();
        assert!(matches!(e.eval(&Bindings { t: Some(i64::MAX), ..Default::default() }), Err(ExprError::Overflow(_))));
    }
}
