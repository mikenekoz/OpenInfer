//! OpenInfer 原语接口与组合机制。
//!
//! 这里是整个框架最需要一次定对的源码接口：
//! - 原语：内核提供的少量底层机制（见 docs/design.md 第 2.0 节）
//! - 组合机制：trait + 构造函数 + 注册名
//!
//! 组件级 trait 按需提取：出现第二种实现时再加入本 crate。

/// 显存区域分配。
pub mod memory {}

/// 块存储：物理块分配回收、引用计数、租约。
pub mod blocks {}

/// 异步拷贝 / 传输：提交、完成事件。
pub mod transfer {}

/// stream 与 event。
pub mod stream {}

/// 算子调用（经算子注册表，对接算子 C ABI）。
pub mod ops {}

/// 统一时间线追踪打点。
pub mod trace {}

/// 组合机制：注册表、配置树到对象树的构造。
pub mod registry {}
