// Copyright 2024 Google LLC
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

use proc_macro::TokenStream;
use syn::{parse::Parser, FnArg, GenericParam};

#[proc_macro_attribute]
pub fn safe_arch_entrypoint(args: TokenStream, input: TokenStream) -> TokenStream {
    use quote::quote;
    use syn::{parse_macro_input, Item, Signature};

    let target_features =
        syn::punctuated::Punctuated::<syn::LitStr, syn::Token![,]>::parse_terminated
            .parse(args)
            .unwrap();

    if target_features.is_empty() {
        panic!("safe_arch_entrypoint requires at least one target feature");
    }

    let feature_names = target_features.iter().map(|x| x.value()).collect::<Vec<_>>();
    for feat in &feature_names {
        if feat.is_empty() || feat.contains(',') {
            panic!("invalid target feature: {:?}", feat);
        }
    }
    let tf = feature_names.join(",");

    let f_checks = target_features
        .iter()
        .map(|x| {
            quote! { ::std::arch::is_x86_feature_detected!(#x) }
        })
        .collect::<Vec<_>>();

    let Item::Fn(func) = parse_macro_input!(input as Item) else {
        panic!("safe_arch_entrypoint not applied to a function");
    };
    let attrs = &func.attrs;
    let vis = &func.vis;
    let block = &func.block;
    let Signature {
        constness,
        asyncness,
        unsafety,
        abi,
        fn_token,
        ident,
        generics,
        paren_token: _paren_token,
        inputs,
        variadic,
        output,
    } = &func.sig;

    if unsafety.is_some() {
        panic!("safe_arch_entrypoint applied to already-unsafe function");
    }
    if constness.is_some() {
        panic!("safe_arch_entrypoint cannot be applied to const functions");
    }
    if asyncness.is_some() {
        panic!("safe_arch_entrypoint cannot be applied to async functions");
    }
    if variadic.is_some() {
        panic!("safe_arch_entrypoint cannot be applied to variadic functions");
    }

    let generics_names = generics
        .params
        .iter()
        .filter_map(|x| match x {
            GenericParam::Type(t) => Some(t.ident.clone()),
            GenericParam::Const(c) => Some(c.ident.clone()),
            _ => None,
        })
        .collect::<Vec<_>>();
    let inner_generics = if generics_names.is_empty() {
        quote! {}
    } else {
        quote! { :: < #(#generics_names),* > }
    };
    let (impl_generics, _, where_clause) = generics.split_for_impl();

    let mut outer_inputs = Vec::with_capacity(inputs.len());
    let mut arg_names = Vec::with_capacity(inputs.len());
    for (idx, input) in inputs.iter().enumerate() {
        match input {
            FnArg::Typed(pat_type) => {
                let ident = syn::Ident::new(
                    &format!("__safe_arch_arg_{idx}"),
                    proc_macro2::Span::mixed_site(),
                );
                let arg_attrs = &pat_type.attrs;
                let ty = &pat_type.ty;
                outer_inputs.push(quote! { #(#arg_attrs)* #ident: #ty });
                arg_names.push(quote! { #ident });
            }
            FnArg::Receiver(_) => {
                panic!("safe_arch_entrypoint cannot be applied to methods with a self receiver");
            }
        }
    }

    quote! {
        #(#attrs)* #vis #abi
        #fn_token #ident #impl_generics (#(#outer_inputs),*) #output #where_clause {
            #[target_feature(enable = #tf)]
            fn __safe_arch_inner_fn #impl_generics (#inputs) #output #where_clause {
                #block
            }
            if #(#f_checks &&)* true {
                // SAFETY: target features are checked by the if condition.
                unsafe {
                    __safe_arch_inner_fn #inner_generics (#(#arg_names,)*)
                }
            } else {
                panic!("Your CPU does not support some required target features");
            }
        }
    }
    .into()
}
