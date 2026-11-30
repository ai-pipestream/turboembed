const BASE: u64 = 1_000_000_000;

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct Natural {
    negative: bool,
    limbs: Vec<u32>,
}

impl Natural {
    pub(crate) fn zero() -> Self {
        Self { negative: false, limbs: Vec::new() }
    }

    pub(crate) fn from_u64(mut value: u64) -> Self {
        let mut limbs = Vec::new();
        while value != 0 {
            limbs.push((value % BASE) as u32);
            value /= BASE;
        }
        Self { negative: false, limbs }
    }

    pub(crate) fn from_digits(digits: &[u8]) -> Self {
        let mut out = Self::zero();
        for &digit in digits {
            out.mul_small(10);
            out.add_small(digit as u32);
        }
        out
    }

    pub(crate) fn is_zero(&self) -> bool {
        self.limbs.is_empty()
    }

    pub(crate) fn is_even(&self) -> bool {
        self.limbs.first().is_none_or(|low| low % 2 == 0)
    }

    pub(crate) fn add_small(&mut self, value: u32) {
        let mut carry = value as u64;
        let mut at = 0;
        while carry != 0 {
            if at == self.limbs.len() {
                self.limbs.push(0);
            }
            let next = self.limbs[at] as u64 + carry;
            self.limbs[at] = (next % BASE) as u32;
            carry = next / BASE;
            at += 1;
        }
    }

    pub(crate) fn sub_small(&mut self, value: u32) {
        let mut borrow = value as i64;
        for limb in &mut self.limbs {
            let next = *limb as i64 - borrow;
            if next < 0 {
                *limb = (next + BASE as i64) as u32;
                borrow = 1;
            } else {
                *limb = next as u32;
                borrow = 0;
                break;
            }
        }
        assert_eq!(borrow, 0);
        self.trim();
    }

    pub(crate) fn mul_small(&mut self, value: u32) {
        let mut carry = 0u64;
        for limb in &mut self.limbs {
            let next = *limb as u64 * value as u64 + carry;
            *limb = (next % BASE) as u32;
            carry = next / BASE;
        }
        while carry != 0 {
            self.limbs.push((carry % BASE) as u32);
            carry /= BASE;
        }
    }

    pub(crate) fn pow(base: u32, exponent: u32) -> Self {
        let mut out = Self::from_u64(1);
        for _ in 0..exponent {
            out.mul_small(base);
        }
        out
    }

    pub(crate) fn trim(&mut self) {
        while self.limbs.last() == Some(&0) {
            self.limbs.pop();
        }
    }

    pub(crate) fn cmp_magnitude(&self, other: &Self) -> std::cmp::Ordering {
        self.limbs.len().cmp(&other.limbs.len()).then_with(|| self.limbs.iter().rev().cmp(other.limbs.iter().rev()))
    }

    pub(crate) fn sub_magnitude(&self, other: &Self) -> Self {
        let mut limbs = Vec::with_capacity(self.limbs.len());
        let mut borrow = 0i64;
        for (i, a) in self.limbs.iter().enumerate() {
            let b = other.limbs.get(i).copied().unwrap_or(0);
            let next = *a as i64 - b as i64 - borrow;
            limbs.push(if next < 0 {
                borrow = 1;
                (next + BASE as i64) as u32
            } else {
                borrow = 0;
                next as u32
            });
        }
        let mut out = Self { negative: false, limbs };
        out.trim();
        out
    }

    pub(crate) fn multiply(&self, other: &Self) -> Self {
        if self.is_zero() || other.is_zero() {
            return Self::zero();
        }
        let mut limbs = vec![0u64; self.limbs.len() + other.limbs.len()];
        for (i, a) in self.limbs.iter().enumerate() {
            let mut carry = 0u64;
            for (j, b) in other.limbs.iter().enumerate() {
                let next = limbs[i + j] + *a as u64 * *b as u64 + carry;
                limbs[i + j] = next % BASE;
                carry = next / BASE;
            }
            limbs[i + other.limbs.len()] += carry;
        }
        let mut out = Self { negative: false, limbs: limbs.into_iter().map(|x| x as u32).collect() };
        out.trim();
        out
    }

    pub(crate) fn abs(self) -> Self {
        Self { negative: false, ..self }
    }

    pub(crate) fn decimal_string(&self) -> String {
        if self.is_zero() {
            return "0".into();
        }
        let mut out = self.limbs.last().unwrap().to_string();
        for limb in self.limbs[..self.limbs.len() - 1].iter().rev() {
            out.push_str(&format!("{limb:09}"));
        }
        out
    }
}

impl std::ops::Sub for Natural {
    type Output = Self;
    fn sub(self, other: Self) -> Self {
        match self.cmp_magnitude(&other) {
            std::cmp::Ordering::Less => Self { negative: true, ..other.sub_magnitude(&self) },
            _ => self.sub_magnitude(&other),
        }
    }
}

impl PartialOrd for Natural {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(std::cmp::Ord::cmp(self, other))
    }
}

impl Ord for Natural {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.cmp_magnitude(other)
    }
}

impl std::ops::Mul for Natural {
    type Output = Self;
    fn mul(self, other: Self) -> Self {
        self.multiply(&other)
    }
}

impl std::ops::Mul<Natural> for u64 {
    type Output = Natural;
    fn mul(self, other: Natural) -> Natural {
        Natural::from_u64(self).multiply(&other)
    }
}

impl std::ops::Add<u8> for Natural {
    type Output = Self;
    fn add(mut self, other: u8) -> Self {
        self.add_small(other as u32);
        self
    }
}

impl std::ops::Sub<u8> for Natural {
    type Output = Self;
    fn sub(mut self, other: u8) -> Self {
        self.sub_small(other as u32);
        self
    }
}

impl std::ops::Rem<u64> for Natural {
    type Output = Self;
    fn rem(self, other: u64) -> Self {
        assert_eq!(other, 2);
        Self::from_u64((!self.is_even()) as u64)
    }
}

impl std::fmt::Display for Natural {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.decimal_string())
    }
}
