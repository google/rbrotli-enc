// Copyright 2026 Google LLC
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

use safe_arch_macro::safe_arch_entrypoint;

// Intentionally shadow `is_x86_feature_detected!` in local scope to ensure the macro uses
// `::std::arch::is_x86_feature_detected!`.
#[allow(unused_macros)]
macro_rules! is_x86_feature_detected {
    ($($tt:tt)*) => {
        false
    };
}

fn inner_fn(x: i32) -> i32 {
    x + 1
}

#[safe_arch_entrypoint("sse2")]
fn entrypoint_ignores_shadowed_macro(mut x: i32, _: u8, (a, b): (i32, i32)) -> i32 {
    x += a + b;
    inner_fn(x)
}

#[test]
fn test_safe_arch_entrypoint_patterns_and_hygiene() {
    assert_eq!(entrypoint_ignores_shadowed_macro(10, 99, (3, 4)), 18);
}
