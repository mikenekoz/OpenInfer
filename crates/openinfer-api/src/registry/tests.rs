//! Unit tests for the composition registry (`openinfer_api::registry`).

use std::rc::Rc;

use serde_json::json;

use super::*;

trait Shape {
    fn area(&self) -> f64;
}

struct ShapeSlot;

impl SlotKind for ShapeSlot {
    const NAME: &'static str = "shape";
    const EXTENSIBLE: bool = true;
    type Output = Box<dyn Shape>;
    type Ctx<'a> = f64;
}

struct CounterSlot;

impl SlotKind for CounterSlot {
    const NAME: &'static str = "counter";
    const EXTENSIBLE: bool = false;
    type Output = u32;
    type Ctx<'a> = BuildEnv<'a>;
}

struct EmptySlot;

impl SlotKind for EmptySlot {
    const NAME: &'static str = "empty_slot";
    const EXTENSIBLE: bool = true;
    type Output = ();
    type Ctx<'a> = ();
}

struct GlobalSlot;

impl SlotKind for GlobalSlot {
    const NAME: &'static str = "global_test";
    const EXTENSIBLE: bool = true;
    type Output = u32;
    type Ctx<'a> = ();
}

struct LocalSlot;

impl SlotKind for LocalSlot {
    const NAME: &'static str = "local";
    const EXTENSIBLE: bool = false;
    type Output = Rc<u32>;
    type Ctx<'a> = ();
}

fn default_size() -> u32 {
    2
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SquareConfig {
    #[serde(default = "default_size")]
    size: u32,
}

struct Square {
    side: f64,
}

impl Shape for Square {
    fn area(&self) -> f64 {
        self.side * self.side
    }
}

impl Component for Square {
    const NAME: &'static str = "square";
    const DOC: &'static str = "axis-aligned square";
    type Slot = ShapeSlot;
    type Config = SquareConfig;

    fn validate(cfg: &Self::Config, env: &Env<'_>) -> Result<(), String> {
        if cfg.size == 0 {
            return Err("size must be positive".to_owned());
        }
        if cfg.size > env.max_seq_len {
            return Err("size exceeds max_seq_len".to_owned());
        }
        Ok(())
    }

    fn provides(_: &Self::Config) -> Vec<&'static str> {
        vec!["geom.square"]
    }

    fn build(cfg: Self::Config, scale: &mut f64) -> Result<Box<dyn Shape>, BuildError> {
        Ok(Box::new(Square { side: f64::from(cfg.size) * *scale }))
    }
}

fn default_height() -> f64 {
    1.0
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RectConfig {
    width: f64,
    #[serde(default = "default_height")]
    height: f64,
}

struct Rect {
    w: f64,
    h: f64,
}

impl Shape for Rect {
    fn area(&self) -> f64 {
        self.w * self.h
    }
}

impl Component for Rect {
    const NAME: &'static str = "rect";
    const DOC: &'static str = "rectangle with width and height";
    type Slot = ShapeSlot;
    type Config = RectConfig;

    fn build(cfg: Self::Config, scale: &mut f64) -> Result<Box<dyn Shape>, BuildError> {
        Ok(Box::new(Rect { w: cfg.width * *scale, h: cfg.height * *scale }))
    }
}

fn default_square() -> Slot<ShapeSlot> {
    Slot::of::<Square>(SquareConfig { size: default_size() })
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct NestedHolder {
    #[serde(default = "default_square")]
    inner: Slot<ShapeSlot>,
}

fn default_holder() -> NestedHolder {
    NestedHolder { inner: default_square() }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct GroupConfig {
    #[serde(default = "default_square")]
    primary: Slot<ShapeSlot>,
    #[serde(default)]
    items: Vec<Slot<ShapeSlot>>,
    #[serde(default)]
    extra: Option<Slot<ShapeSlot>>,
    #[serde(default = "default_holder")]
    holder: NestedHolder,
}

struct CompositeShape {
    total: f64,
}

impl Shape for CompositeShape {
    fn area(&self) -> f64 {
        self.total
    }
}

struct Group;

impl Component for Group {
    const NAME: &'static str = "group";
    const DOC: &'static str = "composite shape container";
    type Slot = ShapeSlot;
    type Config = GroupConfig;

    fn children(cfg: &Self::Config, visit: &mut dyn FnMut(&str, &dyn Node)) {
        visit("primary", &cfg.primary);
        for (i, item) in cfg.items.iter().enumerate() {
            visit(&format!("items[{i}]"), item);
        }
        if let Some(extra) = &cfg.extra {
            visit("extra", extra);
        }
        visit("holder.inner", &cfg.holder.inner);
    }

    fn build(cfg: Self::Config, scale: &mut f64) -> Result<Box<dyn Shape>, BuildError> {
        let mut total = cfg.primary.build(scale)?.area();
        for item in cfg.items {
            total += item.build(scale)?.area();
        }
        if let Some(extra) = cfg.extra {
            total += extra.build(scale)?.area();
        }
        total += cfg.holder.inner.build(scale)?.area();
        Ok(Box::new(CompositeShape { total }))
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ListShapeConfig {
    items: Vec<Slot<ShapeSlot>>,
}

struct ListShape;

impl Component for ListShape {
    const NAME: &'static str = "list";
    const DOC: &'static str = "indexed shape list";
    type Slot = ShapeSlot;
    type Config = ListShapeConfig;

    fn children(cfg: &Self::Config, visit: &mut dyn FnMut(&str, &dyn Node)) {
        for (i, item) in cfg.items.iter().enumerate() {
            visit(&format!("[{i}]"), item);
        }
    }

    fn build(cfg: Self::Config, scale: &mut f64) -> Result<Box<dyn Shape>, BuildError> {
        let mut total = 0.0;
        for item in cfg.items {
            total += item.build(scale)?.area();
        }
        Ok(Box::new(CompositeShape { total }))
    }
}

struct DupSquare;

impl Component for DupSquare {
    const NAME: &'static str = "square";
    const DOC: &'static str = "duplicate square name in shape slot";
    type Slot = ShapeSlot;
    type Config = SquareConfig;

    fn build(cfg: Self::Config, scale: &mut f64) -> Result<Box<dyn Shape>, BuildError> {
        Ok(Box::new(Square { side: f64::from(cfg.size) * *scale }))
    }
}

fn default_base() -> u32 {
    10
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct FixedCounterConfig {
    #[serde(default = "default_base")]
    base: u32,
}

struct FixedCounter;

impl Component for FixedCounter {
    const NAME: &'static str = "fixed";
    const DOC: &'static str = "constant counter plus rank";
    type Slot = CounterSlot;
    type Config = FixedCounterConfig;

    fn build(cfg: Self::Config, env: &mut BuildEnv<'_>) -> Result<u32, BuildError> {
        Ok(cfg.base + env.rank)
    }
}

struct CounterSquare;

impl Component for CounterSquare {
    const NAME: &'static str = "square";
    const DOC: &'static str = "same component name in counter slot";
    type Slot = CounterSlot;
    type Config = FixedCounterConfig;

    fn build(cfg: Self::Config, _: &mut BuildEnv<'_>) -> Result<u32, BuildError> {
        Ok(cfg.base * cfg.base)
    }
}

#[derive(Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct CapCounterConfig {
    #[serde(default)]
    need_cuda: bool,
    #[serde(default)]
    need_sync: bool,
    #[serde(default)]
    need_missing: bool,
    #[serde(default)]
    provide_sync: bool,
    #[serde(default)]
    provide_node_caps: bool,
    #[serde(default)]
    fail_validate: bool,
}

struct CapCounter;

impl Component for CapCounter {
    const NAME: &'static str = "cap_counter";
    const DOC: &'static str = "capability test counter";
    type Slot = CounterSlot;
    type Config = CapCounterConfig;

    fn validate(cfg: &Self::Config, _: &Env<'_>) -> Result<(), String> {
        if cfg.fail_validate {
            return Err("cap counter invalid".to_owned());
        }
        Ok(())
    }

    fn needs(cfg: &Self::Config) -> Vec<&'static str> {
        let mut out = Vec::new();
        if cfg.need_cuda {
            out.push("feature.cuda");
        }
        if cfg.need_sync {
            out.push("cap.sync");
        }
        if cfg.need_missing {
            out.push("missing.cap");
        }
        out
    }

    fn provides(cfg: &Self::Config) -> Vec<&'static str> {
        let mut out = Vec::new();
        if cfg.provide_sync {
            out.push("cap.sync");
        }
        if cfg.provide_node_caps {
            out.push("m.node");
            out.push("a.env");
        }
        out
    }

    fn build(_: Self::Config, _: &mut BuildEnv<'_>) -> Result<u32, BuildError> {
        Ok(0)
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct FailingCounterConfig {
    kind: String,
}

struct FailingCounter;

impl Component for FailingCounter {
    const NAME: &'static str = "failing";
    const DOC: &'static str = "always fails during build";
    type Slot = CounterSlot;
    type Config = FailingCounterConfig;

    fn build(cfg: Self::Config, _: &mut BuildEnv<'_>) -> Result<u32, BuildError> {
        if cfg.kind == "device" {
            Err(BuildError::Device("out of memory".to_owned()))
        } else {
            Err(BuildError::Config("bad count".to_owned()))
        }
    }
}

fn default_seven() -> u32 {
    7
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct GlobalCompConfig {
    #[serde(default = "default_seven")]
    value: u32,
}

struct GlobalComp;

impl Component for GlobalComp {
    const NAME: &'static str = "global_item";
    const DOC: &'static str = "registered globally";
    type Slot = GlobalSlot;
    type Config = GlobalCompConfig;

    fn build(cfg: Self::Config, _: &mut ()) -> Result<u32, BuildError> {
        Ok(cfg.value)
    }
}

crate::register_component!(GlobalComp);

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct LocalConfig {}

struct LocalComp;

impl Component for LocalComp {
    const NAME: &'static str = "local_rc";
    const DOC: &'static str = "produces !Send Rc";
    type Slot = LocalSlot;
    type Config = LocalConfig;

    fn build(_: Self::Config, _: &mut ()) -> Result<Rc<u32>, BuildError> {
        Ok(Rc::new(42))
    }
}

#[derive(Serialize, Deserialize)]
struct AlphaConfig {
    alpha: u32,
}

struct AlphaComp;

impl Component for AlphaComp {
    const NAME: &'static str = "alpha_comp";
    const DOC: &'static str = "param key sorts before component";
    type Slot = CounterSlot;
    type Config = AlphaConfig;

    fn build(cfg: Self::Config, _: &mut BuildEnv<'_>) -> Result<u32, BuildError> {
        Ok(cfg.alpha)
    }
}

#[derive(Serialize, Deserialize)]
struct UnitConfig;

struct UnitComp;

impl Component for UnitComp {
    const NAME: &'static str = "unit";
    const DOC: &'static str = "null-serializing config";
    type Slot = CounterSlot;
    type Config = UnitConfig;

    fn build(_: Self::Config, _: &mut BuildEnv<'_>) -> Result<u32, BuildError> {
        Ok(0)
    }
}

#[derive(Serialize, Deserialize)]
struct BadKeyConfig {
    component: String,
}

struct BadKeyComp;

impl Component for BadKeyComp {
    const NAME: &'static str = "bad_key";
    const DOC: &'static str = "config with reserved component field";
    type Slot = CounterSlot;
    type Config = BadKeyConfig;

    fn build(_: Self::Config, _: &mut BuildEnv<'_>) -> Result<u32, BuildError> {
        Ok(0)
    }
}

#[derive(Serialize, Deserialize)]
struct ScalarConfig(u32);

struct ScalarComp;

impl Component for ScalarComp {
    const NAME: &'static str = "scalar";
    const DOC: &'static str = "non-object config";
    type Slot = CounterSlot;
    type Config = ScalarConfig;

    fn build(cfg: Self::Config, _: &mut BuildEnv<'_>) -> Result<u32, BuildError> {
        Ok(cfg.0)
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct FullRoot {
    shape: Slot<ShapeSlot>,
    counter: Slot<CounterSlot>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
#[allow(dead_code)]
struct ShapeRoot {
    shape: Slot<ShapeSlot>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
#[allow(dead_code)]
struct EmptyRoot {
    empty: Slot<EmptySlot>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
#[allow(dead_code)]
struct DeepRoot {
    root: Slot<ShapeSlot>,
}

fn shape_registry() -> Registry {
    let mut reg = Registry::new();
    reg.register::<Square>().unwrap();
    reg.register::<Group>().unwrap();
    reg.register::<Rect>().unwrap();
    reg
}

fn full_registry() -> Registry {
    let mut reg = shape_registry();
    reg.register::<FixedCounter>().unwrap();
    reg.register::<CapCounter>().unwrap();
    reg.register::<FailingCounter>().unwrap();
    reg
}

fn test_graph_and_cache() -> (Graph, CacheSpec) {
    let graph = Graph::from_json(r#"{"version":2,"ops":[],"tensors":[],"nodes":[],"outputs":{}}"#).unwrap();
    let cache = CacheSpec::from_json(r#"{"version":1,"base_block_size":1,"groups":[]}"#).unwrap();
    (graph, cache)
}

fn assert_close(actual: f64, expected: f64) {
    assert!((actual - expected).abs() < 1e-9, "expected {expected}, got {actual}");
}

#[test]
fn nested_tree_parse_and_build() {
    let reg = full_registry();
    let json_text = r#"{
        "shape": {
            "component": "group",
            "primary": {"component": "square", "size": 2},
            "items": [
                {"component": "square", "size": 1},
                {"component": "rect", "width": 3.0, "height": 2.0}
            ],
            "extra": {"component": "square", "size": 3},
            "holder": {"inner": {"component": "rect", "width": 2.0}}
        },
        "counter": {"component": "fixed", "base": 12}
    }"#;

    let parsed: FullRoot = parse_str(&reg, json_text).unwrap();
    assert_eq!(parsed.shape.slot(), "shape");
    assert_eq!(parsed.shape.component(), "group");
    assert_eq!(parsed.counter.slot(), "counter");
    assert_eq!(parsed.counter.component(), "fixed");

    let mut scale = 2.0;
    let built_shape = parsed.shape.build(&mut scale).unwrap();
    // Unscaled areas: 4 + 1 + 6 + 9 + 2 = 22; scaled by 2^2 = 4 => 88.0
    assert_close(built_shape.area(), 88.0);

    let tracer = Tracer::new();
    let mut build_env = BuildEnv::new(&tracer);
    build_env.rank = 3;
    assert_eq!(parsed.counter.build(&mut build_env).unwrap(), 15);

    let value: Value = serde_json::from_str(json_text).unwrap();
    let from_val: FullRoot = parse_value(&reg, value).unwrap();
    let mut unit_scale = 1.0;
    assert_close(from_val.shape.build(&mut unit_scale).unwrap().area(), 22.0);
}

#[test]
fn unknown_component_lists_sorted_names() {
    let reg = shape_registry();
    let err = parse_str::<ShapeRoot>(&reg, r#"{"shape":{"component":"radx"}}"#).unwrap_err();
    assert_eq!(err.path, "shape");
    assert_eq!(err.message, r#"unknown component "radx" for slot shape; registered: group, rect, square"#);
    assert_eq!(
        err.to_string(),
        r#"shape: unknown component "radx" for slot shape; registered: group, rect, square"#
    );
}

#[test]
fn unknown_component_in_empty_slot() {
    let reg = Registry::new();
    let err = parse_str::<EmptyRoot>(&reg, r#"{"empty":{"component":"anything"}}"#).unwrap_err();
    assert_eq!(err.path, "empty");
    assert_eq!(err.message, "no component is registered for slot empty_slot");
}

#[test]
fn unknown_key_path_matches_serde_path_to_error() {
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    #[allow(dead_code)]
    struct PlainRoot {
        shape: PlainGroup,
    }

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    #[allow(dead_code)]
    struct PlainGroup {
        primary: SquareConfig,
    }

    let reg = shape_registry();
    let slot_err = parse_str::<ShapeRoot>(
        &reg,
        r#"{"shape":{"component":"group","primary":{"component":"square","size":1,"extra_key":2}}}"#,
    )
    .unwrap_err();
    let plain_err = parse_str::<PlainRoot>(&reg, r#"{"shape":{"primary":{"size":1,"extra_key":2}}}"#).unwrap_err();

    assert_eq!(slot_err.path, plain_err.path);
    assert!(slot_err.path.starts_with("shape.primary"));
    assert!(slot_err.message.contains("unknown field"));
    assert!(slot_err.message.contains("extra_key"));
}

#[test]
fn wrong_type_path_and_message() {
    let reg = shape_registry();
    let err = parse_str::<ShapeRoot>(&reg, r#"{"shape":{"component":"square","size":"x"}}"#).unwrap_err();
    assert_eq!(err.path, "shape.size");
    assert_eq!(err.message, r#"invalid type: string "x", expected u32"#);
}

#[test]
fn missing_component_key() {
    let reg = shape_registry();
    let err = parse_str::<ShapeRoot>(&reg, r#"{"shape":{"size":2}}"#).unwrap_err();
    assert_eq!(err.path, "shape");
    assert_eq!(err.message, r#"missing "component" (the registered name of a shape component)"#);
}

#[test]
fn non_string_component_key() {
    let reg = shape_registry();
    let err = parse_str::<ShapeRoot>(&reg, r#"{"shape":{"component":42}}"#).unwrap_err();
    assert_eq!(err.path, "shape");
    assert_eq!(err.message, r#""component" must be a string"#);
}

#[test]
fn non_object_node() {
    let reg = shape_registry();
    let err = parse_str::<ShapeRoot>(&reg, r#"{"shape":[1,2]}"#).unwrap_err();
    assert_eq!(err.path, "shape");
    assert_eq!(err.message, r#"expected a shape node: an object with a "component" key"#);
}

#[test]
fn trailing_characters_rejected() {
    let reg = shape_registry();
    let err = parse_str::<Slot<ShapeSlot>>(&reg, r#"{"component":"square"} trailing"#).unwrap_err();
    assert_eq!(err.path, "");
    assert!(err.message.contains("trailing characters"));
    assert_eq!(err.to_string(), err.message);
}

#[test]
fn deep_nested_paths_and_list_indices() {
    let reg = shape_registry();
    let err = parse_str::<DeepRoot>(
        &reg,
        r#"{
            "root": {
                "component": "group",
                "items": [
                    {"component": "square", "size": 1},
                    {
                        "component": "group",
                        "holder": {"inner": {"component": "square", "size": "bad"}}
                    }
                ]
            }
        }"#,
    )
    .unwrap_err();
    assert_eq!(err.path, "root.items[1].holder.inner.size");
    assert_eq!(err.message, r#"invalid type: string "bad", expected u32"#);

    let err_unknown = parse_str::<DeepRoot>(
        &reg,
        r#"{"root":{"component":"group","items":[{"component":"square"},{"component":"missing"}]}}"#,
    )
    .unwrap_err();
    assert_eq!(err_unknown.path, "root.items[1]");
    assert_eq!(err_unknown.message, r#"unknown component "missing" for slot shape; registered: group, rect, square"#);

    let err_value = parse_value::<DeepRoot>(
        &reg,
        json!({
            "root": {
                "component": "group",
                "items": [
                    {"component": "square", "size": 1},
                    {"component": "group", "primary": {"component": "square", "size": "bad"}}
                ]
            }
        }),
    )
    .unwrap_err();
    assert_eq!(err_value.path, "root.items[1].primary.size");
    assert_eq!(err_value.message, r#"invalid type: string "bad", expected u32"#);
}

#[test]
fn defaults_serialize_in_full_and_roundtrip_stable() {
    let reg = shape_registry();
    let parsed: Slot<ShapeSlot> = parse_str(&reg, r#"{"component":"group"}"#).unwrap();
    let json1 = serde_json::to_string(&parsed).unwrap();

    let val1: Value = serde_json::from_str(&json1).unwrap();
    assert_eq!(
        val1,
        json!({
            "component": "group",
            "primary": {"component": "square", "size": 2},
            "items": [],
            "extra": null,
            "holder": {"inner": {"component": "square", "size": 2}}
        })
    );

    let reparsed: Slot<ShapeSlot> = parse_str(&reg, &json1).unwrap();
    let json2 = serde_json::to_string(&reparsed).unwrap();
    assert_eq!(json1, json2);
}

#[test]
fn serialize_component_first_debug_and_invalid_params() {
    let alpha = Slot::of::<AlphaComp>(AlphaConfig { alpha: 5 });
    assert_eq!(serde_json::to_string(&alpha).unwrap(), r#"{"component":"alpha_comp","alpha":5}"#);
    assert_eq!(format!("{alpha:?}"), r#"alpha_comp {"alpha":5}"#);

    let unit = Slot::of::<UnitComp>(UnitConfig);
    assert_eq!(serde_json::to_string(&unit).unwrap(), r#"{"component":"unit"}"#);
    assert_eq!(format!("{unit:?}"), "unit {}");

    let bad_key = Slot::of::<BadKeyComp>(BadKeyConfig { component: "x".to_owned() });
    let err = serde_json::to_string(&bad_key).unwrap_err();
    assert_eq!(
        err.to_string(),
        r#"config of component "bad_key" must serialize to a JSON object without a "component" key"#
    );

    let scalar = Slot::of::<ScalarComp>(ScalarConfig(1));
    let err = serde_json::to_string(&scalar).unwrap_err();
    assert_eq!(
        err.to_string(),
        r#"config of component "scalar" must serialize to a JSON object without a "component" key"#
    );
}

#[test]
fn check_validate_error_carries_node_path() {
    let reg = shape_registry();
    let (graph, cache) = test_graph_and_cache();

    // Defaulted primary child has size = 2, which exceeds max_seq_len = 1.
    let defaulted: Slot<ShapeSlot> = parse_str(&reg, r#"{"component":"group"}"#).unwrap();
    let tight_env = Env::new(&graph, &cache, 1, 64, 8, 1024);
    let err = check(&[("root", &defaulted)], &tight_env, &[]).unwrap_err();
    assert_eq!(err.path, "root.primary");
    assert_eq!(err.message, "size exceeds max_seq_len");

    // Non-defaulted child at list index with zero size.
    let nested: Slot<ShapeSlot> = parse_str(
        &reg,
        r#"{"component":"group","items":[{"component":"square","size":1},{"component":"square","size":0}]}"#,
    )
    .unwrap();
    let wide_env = Env::new(&graph, &cache, 16, 64, 8, 1024);
    let err = check(&[("root", &nested)], &wide_env, &[]).unwrap_err();
    assert_eq!(err.path, "root.items[1]");
    assert_eq!(err.message, "size must be positive");

    // Child key starting with '[' joins without a dot.
    let list_slot = Slot::of::<ListShape>(ListShapeConfig {
        items: vec![
            Slot::of::<Square>(SquareConfig { size: 1 }),
            Slot::of::<Square>(SquareConfig { size: 0 }),
        ],
    });
    let err = check(&[("root.items", &list_slot)], &wide_env, &[]).unwrap_err();
    assert_eq!(err.path, "root.items[1]");
    assert_eq!(err.message, "size must be positive");
}

#[test]
fn check_capabilities_from_other_node_and_provided() {
    let (graph, cache) = test_graph_and_cache();
    let env = Env::new(&graph, &cache, 16, 64, 8, 1024);

    let consumer = Slot::of::<CapCounter>(CapCounterConfig {
        need_cuda: true,
        need_sync: true,
        ..Default::default()
    });
    // Placed after consumer to confirm all provides are gathered before checking needs.
    let provider = Slot::of::<CapCounter>(CapCounterConfig { provide_sync: true, ..Default::default() });

    check(&[("first", &consumer), ("second", &provider)], &env, &["feature.cuda"]).unwrap();
}

#[test]
fn check_missing_capability_lists_sorted_deduplicated_available() {
    let (graph, cache) = test_graph_and_cache();
    let env = Env::new(&graph, &cache, 16, 64, 8, 1024);

    let provider = Slot::of::<CapCounter>(CapCounterConfig { provide_node_caps: true, ..Default::default() });
    let missing = Slot::of::<CapCounter>(CapCounterConfig { need_missing: true, ..Default::default() });

    let err = check(&[("first", &provider), ("second", &missing)], &env, &["z.env", "a.env", "z.env"]).unwrap_err();
    assert_eq!(err.path, "second");
    assert_eq!(err.message, r#"cap_counter needs capability "missing.cap"; available: [a.env, m.node, z.env]"#);

    let err_empty = check(&[("only", &missing)], &env, &[]).unwrap_err();
    assert_eq!(err_empty.path, "only");
    assert_eq!(err_empty.message, r#"cap_counter needs capability "missing.cap"; available: []"#);
}

#[test]
fn check_runs_validate_pass_before_capabilities() {
    let (graph, cache) = test_graph_and_cache();
    let env = Env::new(&graph, &cache, 16, 64, 8, 1024);

    let missing_cap = Slot::of::<CapCounter>(CapCounterConfig { need_missing: true, ..Default::default() });
    let invalid = Slot::of::<CapCounter>(CapCounterConfig { fail_validate: true, ..Default::default() });

    let err = check(&[("first", &missing_cap), ("second", &invalid)], &env, &[]).unwrap_err();
    assert_eq!(err.path, "second");
    assert_eq!(err.message, "cap counter invalid");
}

#[test]
fn duplicate_registration_fails_and_same_name_across_slots_succeeds() {
    let mut reg = Registry::new();
    reg.register::<Square>().unwrap();

    let err = reg.register::<DupSquare>().unwrap_err();
    assert_eq!(
        err,
        RegistryError {
            slot: "shape",
            name: "square",
            first: env!("CARGO_PKG_NAME"),
            second: env!("CARGO_PKG_NAME"),
        }
    );

    reg.register::<CounterSquare>().unwrap();
}

#[test]
fn components_listing_sorted_with_defaults_and_metadata() {
    let mut reg = Registry::new();
    reg.register::<Square>().unwrap();
    reg.register::<Rect>().unwrap();
    reg.register::<FixedCounter>().unwrap();

    let list = reg.components();
    let keys: Vec<_> = list.iter().map(|c| (c.slot, c.name)).collect();
    assert_eq!(keys, &[("counter", "fixed"), ("shape", "rect"), ("shape", "square")]);

    let fixed = &list[0];
    assert!(!fixed.extensible);
    assert_eq!(fixed.doc, "constant counter plus rank");
    assert_eq!(fixed.krate, env!("CARGO_PKG_NAME"));
    let mut fixed_defaults = Map::new();
    fixed_defaults.insert("base".to_owned(), Value::from(10u32));
    assert_eq!(fixed.defaults, Some(fixed_defaults));

    let rect = &list[1];
    assert!(rect.extensible);
    assert_eq!(rect.krate, env!("CARGO_PKG_NAME"));
    assert_eq!(rect.defaults, None);

    let square = &list[2];
    assert!(square.extensible);
    assert_eq!(square.krate, env!("CARGO_PKG_NAME"));
    let mut square_defaults = Map::new();
    square_defaults.insert("size".to_owned(), Value::from(2u32));
    assert_eq!(square.defaults, Some(square_defaults));
}

#[test]
fn build_errors_prefixed_and_keep_kind() {
    let tracer = Tracer::new();
    let mut env = BuildEnv::new(&tracer);

    let dev = Slot::of::<FailingCounter>(FailingCounterConfig { kind: "device".to_owned() });
    match dev.build(&mut env) {
        Err(BuildError::Device(msg)) => assert_eq!(msg, r#"counter "failing": out of memory"#),
        other => panic!("expected BuildError::Device, got {other:?}"),
    }

    let cfg = Slot::of::<FailingCounter>(FailingCounterConfig { kind: "config".to_owned() });
    match cfg.build(&mut env) {
        Err(BuildError::Config(msg)) => assert_eq!(msg, r#"counter "failing": bad count"#),
        other => panic!("expected BuildError::Config, got {other:?}"),
    }
}

#[test]
fn global_registry_discovers_inventory_component() {
    let global = Registry::global().unwrap();
    let info = global
        .components()
        .into_iter()
        .find(|c| c.slot == "global_test" && c.name == "global_item")
        .expect("GlobalComp registered via register_component!");
    assert!(info.extensible);
    assert_eq!(info.doc, "registered globally");
    assert_eq!(info.krate, env!("CARGO_PKG_NAME"));
    let mut expected_defaults = Map::new();
    expected_defaults.insert("value".to_owned(), Value::from(7u32));
    assert_eq!(info.defaults, Some(expected_defaults));

    let slot: Slot<GlobalSlot> = parse_str(global, r#"{"component":"global_item"}"#).unwrap();
    assert_eq!(slot.build(&mut ()).unwrap(), 7);

    // Outside parse_str/parse_value, Slot::deserialize falls back to Registry::global().
    let direct: Slot<GlobalSlot> = serde_json::from_str(r#"{"component":"global_item","value":9}"#).unwrap();
    assert_eq!(direct.build(&mut ()).unwrap(), 9);
}

#[test]
fn nested_parse_restores_current_registry_on_error() {
    struct RestoreHarness {
        shape: Slot<ShapeSlot>,
    }

    impl<'de> Deserialize<'de> for RestoreHarness {
        fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
            let empty = Registry::new();
            assert!(parse_str::<Slot<ShapeSlot>>(&empty, r#"{"component":"square"}"#).is_err());
            let shape = Slot::<ShapeSlot>::deserialize(deserializer)?;
            Ok(Self { shape })
        }
    }

    let reg = shape_registry();
    let parsed: RestoreHarness = parse_str(&reg, r#"{"component":"square","size":3}"#).unwrap();
    assert_eq!(parsed.shape.component(), "square");
    let mut scale = 1.0;
    assert_close(parsed.shape.build(&mut scale).unwrap().area(), 9.0);
}

#[test]
fn slot_is_send_sync_even_when_output_is_not_send() {
    fn assert_send_sync<T: Send + Sync>() {}

    assert_send_sync::<Slot<LocalSlot>>();
    let slot = Slot::of::<LocalComp>(LocalConfig {});
    assert_eq!(*slot.build(&mut ()).unwrap(), 42);
}
