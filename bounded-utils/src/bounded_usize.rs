// Copyright 2025 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

use std::ops::{BitAnd, BitOr};

use zerocopy::{AsBytes, FromZeroes};

const _: () = assert!(std::mem::size_of::<usize>() < std::mem::size_of::<u128>());

macro_rules! make_bounded_type {
    ($d:tt, $BoundedType:ident, $array_macro:ident, $ty:ident) => {
        /// A struct containing a `$ty` guaranteed to be smaller than `MAX`.
        // Invariant: self.0 <= MAX.
        #[derive(PartialEq, Eq, PartialOrd, Ord, Clone, Copy, Debug, AsBytes, FromZeroes)]
        #[repr(transparent)]
        pub struct $BoundedType<const MAX: usize>($ty);

        impl<const MAX: usize> $BoundedType<MAX> {
            /// Maximum valid value for this bounded type.
            ///
            /// ```compile_fail
            /// use bounded_utils::BoundedU8;
            /// let _ = BoundedU8::<256>::MAX;
            /// ```
            pub const MAX: Self = {
                assert!(MAX <= $ty::MAX as usize);
                $BoundedType(MAX as $ty)
            };

            /// Constructs a new $BoundedType without checking that the bound
            /// is indeed satisfied.
            ///
            /// # Safety
            /// `val` must be less than or equal to `MAX`.
            pub const unsafe fn new_unchecked(val: $ty) -> $BoundedType<MAX> {
                const { assert!(std::mem::size_of::<$ty>() <= std::mem::size_of::<usize>()) };
                debug_assert!((val as usize) <= MAX);
                $BoundedType(val)
            }

            pub const fn new(val: $ty) -> Option<$BoundedType<MAX>> {
                if (val as usize) <= MAX {
                    const { assert!(std::mem::size_of::<$ty>() <= std::mem::size_of::<usize>()) };
                    Some($BoundedType(val))
                } else {
                    None
                }
            }

            pub const fn new_masked(val: $ty) -> $BoundedType<MAX> {
                const { assert!((MAX as u128 + 1).is_power_of_two()) };
                $BoundedType(val & (MAX as $ty))
            }

            pub const fn constant<const VAL: usize>() -> $BoundedType<MAX> {
                const {
                    assert!(VAL <= $ty::MAX as usize);
                    assert!(VAL <= MAX);
                }
                $BoundedType(VAL as $ty)
            }

            pub const fn get(&self) -> $ty {
                self.0
            }

            pub const fn tighten<const NEW_BOUND: usize>(&self) -> Option<$BoundedType<NEW_BOUND>> {
                if (self.0 as usize) <= NEW_BOUND {
                    Some($BoundedType(self.0))
                } else {
                    None
                }
            }

            /// Subtracts `SUB` from `self`, tightening the upper bound to `NEW_BOUND`.
            ///
            /// ```compile_fail
            /// use bounded_utils::BoundedUsize;
            /// let _ = BoundedUsize::<100>::MAX.sub::<0, 1>();
            /// ```
            pub const fn sub<const NEW_BOUND: usize, const SUB: usize>(
                &self,
            ) -> Option<$BoundedType<NEW_BOUND>> {
                const {
                    assert!(MAX as u128 <= NEW_BOUND as u128 + SUB as u128);
                    assert!(SUB <= $ty::MAX as usize);
                }
                match self.0.checked_sub(SUB as $ty) {
                    Some(x) => Some($BoundedType(x)),
                    None => None,
                }
            }

            pub const fn widen<const NEW_BOUND: usize>(&self) -> $BoundedType<NEW_BOUND> {
                const { assert!(NEW_BOUND >= MAX) };
                $BoundedType(self.0)
            }

            /// Adds `ADD` to `self`, widening the upper bound to `NEW_BOUND`.
            ///
            /// ```compile_fail
            /// use bounded_utils::BoundedU8;
            /// let _ = BoundedU8::<200>::MAX.add::<300, 100>();
            /// ```
            pub const fn add<const NEW_BOUND: usize, const ADD: usize>(
                &self,
            ) -> $BoundedType<NEW_BOUND> {
                const {
                    assert!(MAX as u128 + ADD as u128 <= $ty::MAX as u128);
                    assert!(NEW_BOUND as u128 >= MAX as u128 + ADD as u128);
                }
                $BoundedType(self.0 + ADD as $ty)
            }

            pub const fn mod_add(&self, val: $ty) -> $BoundedType<MAX> {
                const { assert!(MAX <= $ty::MAX as usize) };
                if MAX == usize::MAX {
                    $BoundedType(self.0.wrapping_add(val))
                } else if (MAX as u128 + $ty::MAX as u128) <= usize::MAX as u128 {
                    $BoundedType(((self.0 as usize + val as usize) % MAX.saturating_add(1)) as $ty)
                } else {
                    let m = MAX.saturating_add(1);
                    let v = (val as usize) % m;
                    let rem = m - self.0 as usize;
                    let res = if v >= rem {
                        v - rem
                    } else {
                        self.0 as usize + v
                    };
                    $BoundedType(res as $ty)
                }
            }
        }

        impl<const MAX: usize> BitOr for $BoundedType<MAX> {
            type Output = $BoundedType<MAX>;
            fn bitor(self, rhs: Self) -> Self::Output {
                const { assert!((MAX as u128 + 1).is_power_of_two()) };
                $BoundedType(self.0 | rhs.0)
            }
        }

        impl<const MAX: usize> BitAnd for $BoundedType<MAX> {
            type Output = $BoundedType<MAX>;
            fn bitand(self, rhs: Self) -> Self::Output {
                $BoundedType(self.0 & rhs.0)
            }
        }

#[rustfmt::skip]
        #[macro_export]
        macro_rules! $array_macro {
            ($d($i:expr),* $d(,)?) => {
                [$d($crate::$BoundedType::constant::<{$i}>()),*]
            };
        }
    };
}

make_bounded_type!(
    $,
    BoundedUsize,
    bounded_usize_array,
    usize
);
make_bounded_type!($, BoundedU8, bounded_u8_array, u8);
make_bounded_type!($, BoundedU32, bounded_u32_array, u32);

impl BoundedUsize<255> {
    pub fn from_u8(val: u8) -> BoundedUsize<255> {
        BoundedUsize(val as usize)
    }
}

impl<const BOUND: usize> From<BoundedU8<BOUND>> for BoundedUsize<BOUND> {
    fn from(value: BoundedU8<BOUND>) -> Self {
        BoundedUsize(value.0 as usize)
    }
}

impl<const BOUND: usize> From<BoundedU32<BOUND>> for BoundedUsize<BOUND> {
    fn from(value: BoundedU32<BOUND>) -> Self {
        const _: () = assert!(std::mem::size_of::<u32>() <= std::mem::size_of::<usize>());
        BoundedUsize(value.0 as usize)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sub_allows_wider_bound() {
        assert_eq!(BoundedUsize::<10>::MAX.sub::<10, 1>().unwrap().get(), 9);
    }

    #[test]
    fn test_mod_add_overflow() {
        let umax = BoundedUsize::<{ usize::MAX }>::MAX;
        assert_eq!(umax.mod_add(1).get(), 0);
        assert_eq!(umax.mod_add(usize::MAX).get(), usize::MAX - 1);

        let umax_m1 = BoundedUsize::<{ usize::MAX - 1 }>::MAX;
        assert_eq!(umax_m1.mod_add(1).get(), 0);
        assert_eq!(umax_m1.mod_add(usize::MAX).get(), usize::MAX - 1);
    }

    #[test]
    fn test_array_macro_hygiene() {
        let arr: [BoundedU8<10>; 2] = bounded_u8_array!(1, 10);
        assert_eq!(arr.map(|x| x.get()), [1, 10]);
    }
}
