//! RenderMan Interface Bytestream (RIB) parser, writer, and callback interface.

pub mod callbacks;
pub mod declare;
pub mod error;
pub mod lexer;
pub mod param;
pub mod parser;
pub mod writer;

pub use callbacks::RiCallbacks;
pub use declare::{DeclSpec, DeclTable, split_inline_token};
pub use error::{Result, RibError};
pub use param::{Param, ParamList, ParamListExt, ParamValue};
pub use parser::{DEFAULT_MAX_ARCHIVE_DEPTH, RibParser};
pub use writer::{RibWriter, catrib};
