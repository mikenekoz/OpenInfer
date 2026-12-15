//! The registry, with toy slots: a `shape` node builds its area, given a scale.

use std::rc::Rc;

use serde_json::json;

use super::*;

struct ShapeSlot;

impl SlotKind for ShapeSlot {
    const NAME: &'static str = "shape";
    const EXTENSIBLE: bool = true;
    type Output = f64;
    type Ctx<'a> = f64;
}

/// Builds something that cannot leave its thread.
struct LocalSlot;

impl SlotKind for LocalSlot {
    const NAME: &'static str = "local";
    const EXTENSIBLE: bool = false;
    type Output = Rc<u32>;
    type Ctx<'a> = BuildEnv<'a>;
}

/// A component with its config: `toy!(Type "name" in Slot { fields } build, other trait items)`.
macro_rules! toy {
    ($ty:ident $name:literal in $slot:ident { $($(#[$attr:meta])* $field:ident: $fty:ty),* }
     $build:expr $(, $item:item)*) => {
        #[derive(Serialize, Deserialize)]
        #[serde(deny_unknown_fields)]
        struct $ty { $($(#[$attr])* $field: $fty),* }

        impl Component for $ty {
            const NAME: &'static str = $name;
            const DOC: &'static str = concat!("the ", $name);
            type Slot = $slot;
            type Config = Self;
            $($item)*
            fn build(
                cfg: Self,
                ctx: &mut <$slot as SlotKind>::Ctx<'_>,
            ) -> Result<<$slot as SlotKind>::Output, BuildError> {
                #[allow(clippy::redundant_closure_call)]
                ($build)(cfg, ctx)
            }
        }
    };
}

toy!(Square "square" in ShapeSlot { #[serde(default = "two")] size: u32 }
|c: Square, scale: &mut f64| Ok(f64::from(c.size * c.size) * *scale),
fn validate(cfg: &Self, env: &Env<'_>) -> Result<(), String> {
    if cfg.size > env.max_seq_len { Err(format!("size {} is too large", cfg.size)) } else { Ok(()) }
});

fn two() -> u32 {
    2
}

fn square() -> Slot<ShapeSlot> {
    Slot::of::<Square>(Square { size: two() })
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Frame {
    inner: Slot<ShapeSlot>,
}

// a child of every form: defaulted, in a list, optional, inside a plain struct
toy!(Group "group" in ShapeSlot {
    #[serde(default = "square")] first: Slot<ShapeSlot>,
    #[serde(default)] items: Vec<Slot<ShapeSlot>>,
    #[serde(default)] extra: Option<Slot<ShapeSlot>>,
    #[serde(default)] frame: Option<Frame>
}
|c: Group, scale: &mut f64| {
    let children = [c.first].into_iter().chain(c.items).chain(c.extra).chain(c.frame.map(|f| f.inner));
    children.map(|s| s.build(scale)).sum()
},
fn children(cfg: &Self, visit: &mut dyn FnMut(&str, &dyn Node)) {
    visit("first", &cfg.first);
    for (i, item) in cfg.items.iter().enumerate() {
        visit(&format!("items[{i}]"), item);
    }
    if let Some(extra) = &cfg.extra {
        visit("extra", extra);
    }
    if let Some(frame) = &cfg.frame {
        visit("frame.inner", &frame.inner);
    }
});

toy!(Powered "powered" in ShapeSlot {} |_, _: &mut f64| Ok(0.0),
    fn needs(_: &Self) -> Vec<&'static str> { vec!["test.power"] });
toy!(Generator "generator" in ShapeSlot {} |_, _: &mut f64| Ok(0.0),
    fn provides(_: &Self) -> Vec<&'static str> { vec!["test.power"] });

toy!(Failing "failing" in ShapeSlot { device: bool } |c: Failing, _: &mut f64| {
    Err(if c.device { BuildError::Device("out of memory".into()) } else { BuildError::Config("bad size".into()) })
});

toy!(OtherSquare "square" in ShapeSlot {} |_, _: &mut f64| Ok(0.0));
toy!(LocalSquare "square" in LocalSlot {} |_, env: &mut BuildEnv<'_>| Ok(Rc::new(env.world_size)));
toy!(Reserved "reserved" in ShapeSlot { component: u32 } |_, _: &mut f64| Ok(0.0));

// the only one registered for the whole binary
toy!(Global "global" in LocalSlot {} |_, _: &mut BuildEnv<'_>| Ok(Rc::new(7)));
crate::register_component!(Global);

#[derive(Debug, Deserialize)]
struct Root {
    root: Slot<ShapeSlot>,
}

fn registry() -> Registry {
    let mut r = Registry::new();
    r.register::<Square>().unwrap();
    r.register::<Group>().unwrap();
    r.register::<Powered>().unwrap();
    r.register::<Generator>().unwrap();
    r.register::<Failing>().unwrap();
    r
}

fn root(node: Value) -> Slot<ShapeSlot> {
    parse_value::<Root>(&registry(), json!({ "root": node })).unwrap().root
}

fn parse_error(node: Value) -> String {
    parse_value::<Root>(&registry(), json!({ "root": node })).unwrap_err().to_string()
}

#[test]
fn a_nested_tree_parses_and_builds() {
    let node = root(json!({
        "component": "group",
        "first": {"component": "square", "size": 1},
        "items": [{"component": "square"}, {"component": "group"}],
        "extra": {"component": "square", "size": 3},
        "frame": {"inner": {"component": "square", "size": 4}},
    }));
    assert_eq!((node.slot(), node.component()), ("shape", "group"));
    assert_eq!(node.build(&mut 10.0).unwrap(), 10.0 * (1.0 + 4.0 + 4.0 + 9.0 + 16.0));
}

#[test]
fn node_errors_say_what_is_wrong_and_where() {
    assert_eq!(
        parse_error(json!({"component": "sqare"})),
        r#"root: unknown component "sqare" for slot shape; registered: failing, generator, group, powered, square"#
    );
    assert_eq!(
        parse_error(json!({"size": 2})),
        r#"root: missing "component" (the registered name of a shape component)"#
    );
    assert_eq!(parse_error(json!({"component": 2})), r#"root: "component" must be a string"#);
    assert_eq!(parse_error(json!([2])), r#"root: expected a shape node: an object with a "component" key"#);
    assert_eq!(parse_error(json!({"component": "failing"})), "root: missing field `device`");
    let none = parse_value::<Root>(&Registry::new(), json!({"root": {"component": "square"}})).unwrap_err();
    assert_eq!(none.to_string(), "root: no component is registered for slot shape");
}

#[test]
fn paths_join_across_nodes_and_lists() {
    let bad = json!({"component": "square", "size": "x"});
    let wrong_type = r#"invalid type: string "x", expected u32"#;
    let in_items = |node: Value| json!({"component": "group", "items": [{"component": "square"}, node]});
    assert_eq!(parse_error(bad.clone()), format!("root.size: {wrong_type}"));
    assert_eq!(parse_error(in_items(bad.clone())), format!("root.items[1].size: {wrong_type}"));
    let framed = json!({"component": "group", "frame": {"inner": bad}});
    assert_eq!(parse_error(in_items(framed)), format!("root.items[1].frame.inner.size: {wrong_type}"));
    let unknown = parse_error(in_items(json!({"component": "oval"})));
    assert!(unknown.starts_with(r#"root.items[1]: unknown component "oval""#), "{unknown}");
    // an unknown key is reported at the key
    let extra = parse_error(in_items(json!({"component": "square", "sise": 1})));
    assert!(extra.starts_with("root.items[1].sise: unknown field `sise`"), "{extra}");
}

#[test]
fn an_error_dropped_on_the_way_does_not_leak_into_a_later_one() {
    #[derive(Debug, Deserialize)]
    #[serde(untagged)]
    enum Either {
        #[allow(dead_code)]
        Node(Slot<ShapeSlot>),
        #[allow(dead_code)]
        Text(String),
    }
    let e = parse_value::<Vec<Either>>(&registry(), json!(["a", 1])).unwrap_err();
    assert_eq!(e.path, "[1]");
    assert!(e.message.contains("did not match any variant"), "{e}");
}

#[test]
fn text_is_parsed_whole() {
    let parsed: Root = parse_str(&registry(), r#"{"root": {"component": "square", "size": 5}}"#).unwrap();
    assert_eq!(parsed.root.build(&mut 1.0).unwrap(), 25.0);
    let e = parse_str::<Root>(&registry(), r#"{"root": {"component": "square"}} more"#).unwrap_err();
    assert!(e.path.is_empty() && e.message.starts_with("trailing characters"), "{e}");
}

#[test]
fn serializing_fills_in_defaults_and_is_stable() {
    let resolved =
        serde_json::to_value(root(json!({"component": "group", "items": [{"component": "square"}]}))).unwrap();
    let default = json!({"component": "square", "size": 2});
    assert_eq!(
        resolved,
        json!({"component": "group", "first": default, "items": [default], "extra": null, "frame": null})
    );
    assert_eq!(serde_json::to_value(root(resolved.clone())).unwrap(), resolved);

    assert_eq!(serde_json::to_string(&square()).unwrap(), r#"{"component":"square","size":2}"#);
    assert_eq!(format!("{:?}", square()), r#"square {"size":2}"#);
    let e = serde_json::to_string(&Slot::of::<Reserved>(Reserved { component: 1 })).unwrap_err();
    assert_eq!(
        e.to_string(),
        r#"config of component "reserved" must serialize to a JSON object without a "component" key"#
    );
}

#[test]
fn check_validates_every_node_then_matches_capabilities() {
    let graph = Graph::from_json(r#"{"version":2,"ops":[],"tensors":[],"nodes":[],"outputs":{}}"#).unwrap();
    let cache = CacheSpec::from_json(r#"{"version":1,"base_block_size":1,"groups":[]}"#).unwrap();
    let run = |max_seq_len, node: Value, provided: &[&str]| {
        let env = Env::new(&graph, &cache, max_seq_len, 64, 8, 1024);
        check(&[("a", &root(node)), ("b", &square())], &env, provided).map_err(|e| e.to_string())
    };
    let group = |items: Value| json!({"component": "group", "items": items});
    let powered = json!({"component": "powered"});

    // a node filled in by a default is checked too
    assert_eq!(run(1, group(json!([])), &[]).unwrap_err(), "a.first: size 2 is too large");
    let nested = group(json!([group(json!([{"component": "square", "size": 9}]))]));
    assert_eq!(run(8, nested, &[]).unwrap_err(), "a.items[0].items[0]: size 9 is too large");

    // provided by the environment, or by a node that comes later
    assert_eq!(run(8, powered.clone(), &["test.power"]), Ok(()));
    assert_eq!(run(8, group(json!([powered, {"component": "generator"}])), &[]), Ok(()));
    let missing = |list: &str| format!(r#"a.items[0]: powered needs capability "test.power"; available: [{list}]"#);
    assert_eq!(run(8, group(json!([powered])), &["feature.x", "exec.y"]).unwrap_err(), missing("exec.y, feature.x"));
    assert_eq!(run(8, group(json!([powered])), &[]).unwrap_err(), missing(""));
    // validation comes first, whatever the order of the nodes
    assert_eq!(run(1, powered, &[]).unwrap_err(), "b: size 2 is too large");
}

#[test]
fn build_errors_name_the_component_and_keep_their_kind() {
    let build = |device| root(json!({"component": "failing", "device": device})).build(&mut 1.0).unwrap_err();
    assert!(matches!(build(true), BuildError::Device(m) if m == r#"shape "failing": out of memory"#));
    assert!(matches!(build(false), BuildError::Config(m) if m == r#"shape "failing": bad size"#));
}

#[test]
fn a_name_is_unique_within_its_slot() {
    let mut r = registry();
    let krate = env!("CARGO_PKG_NAME");
    let e = r.register::<OtherSquare>().unwrap_err();
    assert_eq!(e, RegistryError { slot: "shape", name: "square", first: krate, second: krate });
    r.register::<LocalSquare>().unwrap();
}

#[test]
fn components_are_listed_with_their_defaults() {
    let mut r = Registry::new();
    r.register::<Square>().unwrap();
    r.register::<Failing>().unwrap();
    r.register::<LocalSquare>().unwrap();
    let krate = env!("CARGO_PKG_NAME");
    assert_eq!(
        serde_json::to_value(r.components()).unwrap(),
        json!([
            {"slot": "local", "extensible": false, "name": "square", "doc": "the square", "crate": krate, "defaults": {}},
            {"slot": "shape", "extensible": true, "name": "failing", "doc": "the failing", "crate": krate, "defaults": null},
            {"slot": "shape", "extensible": true, "name": "square", "doc": "the square", "crate": krate, "defaults": {"size": 2}},
        ])
    );
}

#[test]
fn registered_components_are_found_without_naming_a_registry() {
    let listed = Registry::global().unwrap().components();
    assert!(listed.iter().any(|c| (c.slot, c.name) == ("local", "global")));
    let node: Slot<LocalSlot> = serde_json::from_str(r#"{"component": "global"}"#).unwrap();
    // a node can move to the thread that builds it, whatever it builds
    let built = std::thread::spawn(move || *node.build(&mut BuildEnv::new(&Tracer::new())).unwrap());
    assert_eq!(built.join().unwrap(), 7);
}
