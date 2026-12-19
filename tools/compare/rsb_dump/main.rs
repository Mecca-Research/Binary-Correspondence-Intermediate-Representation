//! IF-9: the four datasets of the Rust serialization benchmark, written as value tapes.
//!
//! Each dataset is generated exactly as the benchmark's `benches/bench.rs` generates it (the
//! benchmark's own `Generate` impls, PCG32 seeded with the first twenty digits of pi, the same
//! counts), then written through serde as a *tape*: the value's leaves in declaration order, with
//! no names and no types -- the schema says what each octet is. Integers and floats are
//! little-endian at their own width (a float's bits, so no value passes through a decimal), a
//! bool one octet, a string or a sequence a u32 count then its elements, an option one octet
//! (0 or 1) then its value, an enum variant its u32 index. The comparator harness
//! (`tools/compare/compare.py`) reads every tape against its schema and pins its digest.
use rand_pcg::Lcg64Xsh32;
use rust_serialization_benchmark::datasets::{log, mesh, minecraft_savedata, mk48};
use rust_serialization_benchmark::generate_vec;
use serde::ser::{self, Serialize};
use std::fmt;
use std::io::Write;

#[derive(Debug)]
struct Error(String);
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for Error {}
impl ser::Error for Error {
    fn custom<T: fmt::Display>(msg: T) -> Self {
        Error(msg.to_string())
    }
}

struct Tape(Vec<u8>);

impl Tape {
    fn count(&mut self, n: usize) -> Result<(), Error> {
        let n = u32::try_from(n).map_err(|_| Error("a count past u32".into()))?;
        self.0.extend_from_slice(&n.to_le_bytes());
        Ok(())
    }
}

macro_rules! le {
    ($name:ident, $ty:ty) => {
        fn $name(self, v: $ty) -> Result<(), Error> {
            self.0.extend_from_slice(&v.to_le_bytes());
            Ok(())
        }
    };
}

impl<'a> ser::Serializer for &'a mut Tape {
    type Ok = ();
    type Error = Error;
    type SerializeSeq = Self;
    type SerializeTuple = Self;
    type SerializeTupleStruct = Self;
    type SerializeTupleVariant = Self;
    type SerializeMap = Self;
    type SerializeStruct = Self;
    type SerializeStructVariant = Self;

    fn serialize_bool(self, v: bool) -> Result<(), Error> {
        self.0.push(v as u8);
        Ok(())
    }
    le!(serialize_i8, i8);
    le!(serialize_i16, i16);
    le!(serialize_i32, i32);
    le!(serialize_i64, i64);
    le!(serialize_u8, u8);
    le!(serialize_u16, u16);
    le!(serialize_u32, u32);
    le!(serialize_u64, u64);
    fn serialize_f32(self, v: f32) -> Result<(), Error> {
        self.0.extend_from_slice(&v.to_bits().to_le_bytes());
        Ok(())
    }
    fn serialize_f64(self, v: f64) -> Result<(), Error> {
        self.0.extend_from_slice(&v.to_bits().to_le_bytes());
        Ok(())
    }
    fn serialize_char(self, v: char) -> Result<(), Error> {
        self.serialize_u32(v as u32)
    }
    fn serialize_str(self, v: &str) -> Result<(), Error> {
        self.count(v.len())?;
        self.0.extend_from_slice(v.as_bytes());
        Ok(())
    }
    fn serialize_bytes(self, v: &[u8]) -> Result<(), Error> {
        self.count(v.len())?;
        self.0.extend_from_slice(v);
        Ok(())
    }
    fn serialize_none(self) -> Result<(), Error> {
        self.0.push(0);
        Ok(())
    }
    fn serialize_some<T: ?Sized + Serialize>(self, v: &T) -> Result<(), Error> {
        self.0.push(1);
        v.serialize(self)
    }
    fn serialize_unit(self) -> Result<(), Error> {
        Ok(())
    }
    fn serialize_unit_struct(self, _: &'static str) -> Result<(), Error> {
        Ok(())
    }
    fn serialize_unit_variant(self, _: &'static str, i: u32, _: &'static str) -> Result<(), Error> {
        self.serialize_u32(i)
    }
    fn serialize_newtype_struct<T: ?Sized + Serialize>(
        self,
        _: &'static str,
        v: &T,
    ) -> Result<(), Error> {
        v.serialize(self)
    }
    fn serialize_newtype_variant<T: ?Sized + Serialize>(
        self,
        _: &'static str,
        i: u32,
        _: &'static str,
        v: &T,
    ) -> Result<(), Error> {
        self.serialize_u32(i)?;
        v.serialize(self)
    }
    fn serialize_seq(self, n: Option<usize>) -> Result<Self, Error> {
        self.count(n.ok_or_else(|| Error("a sequence of unknown length".into()))?)?;
        Ok(self)
    }
    fn serialize_tuple(self, _: usize) -> Result<Self, Error> {
        Ok(self)
    }
    fn serialize_tuple_struct(self, _: &'static str, _: usize) -> Result<Self, Error> {
        Ok(self)
    }
    fn serialize_tuple_variant(
        self,
        _: &'static str,
        i: u32,
        _: &'static str,
        _: usize,
    ) -> Result<Self, Error> {
        self.serialize_u32(i)?;
        Ok(self)
    }
    fn serialize_map(self, n: Option<usize>) -> Result<Self, Error> {
        self.count(n.ok_or_else(|| Error("a map of unknown length".into()))?)?;
        Ok(self)
    }
    fn serialize_struct(self, _: &'static str, _: usize) -> Result<Self, Error> {
        Ok(self)
    }
    fn serialize_struct_variant(
        self,
        _: &'static str,
        i: u32,
        _: &'static str,
        _: usize,
    ) -> Result<Self, Error> {
        self.serialize_u32(i)?;
        Ok(self)
    }
}

macro_rules! compound {
    ($trait:ident, $method:ident) => {
        impl<'a> ser::$trait for &'a mut Tape {
            type Ok = ();
            type Error = Error;
            fn $method<T: ?Sized + Serialize>(&mut self, v: &T) -> Result<(), Error> {
                v.serialize(&mut **self)
            }
            fn end(self) -> Result<(), Error> {
                Ok(())
            }
        }
    };
}
compound!(SerializeSeq, serialize_element);
compound!(SerializeTuple, serialize_element);
compound!(SerializeTupleStruct, serialize_field);
compound!(SerializeTupleVariant, serialize_field);

impl<'a> ser::SerializeMap for &'a mut Tape {
    type Ok = ();
    type Error = Error;
    fn serialize_key<T: ?Sized + Serialize>(&mut self, k: &T) -> Result<(), Error> {
        k.serialize(&mut **self)
    }
    fn serialize_value<T: ?Sized + Serialize>(&mut self, v: &T) -> Result<(), Error> {
        v.serialize(&mut **self)
    }
    fn end(self) -> Result<(), Error> {
        Ok(())
    }
}

impl<'a> ser::SerializeStruct for &'a mut Tape {
    type Ok = ();
    type Error = Error;
    fn serialize_field<T: ?Sized + Serialize>(&mut self, _: &'static str, v: &T) -> Result<(), Error> {
        v.serialize(&mut **self)
    }
    fn end(self) -> Result<(), Error> {
        Ok(())
    }
}

impl<'a> ser::SerializeStructVariant for &'a mut Tape {
    type Ok = ();
    type Error = Error;
    fn serialize_field<T: ?Sized + Serialize>(&mut self, _: &'static str, v: &T) -> Result<(), Error> {
        v.serialize(&mut **self)
    }
    fn end(self) -> Result<(), Error> {
        Ok(())
    }
}

// Nothing up our sleeves: the benchmark's own state and stream, the first twenty digits of pi.
const STATE: u64 = 3141592653;
const STREAM: u64 = 5897932384;

fn rng() -> Lcg64Xsh32 {
    Lcg64Xsh32::new(STATE, STREAM)
}

fn write<T: Serialize>(dir: &std::path::Path, name: &str, value: &T) -> Result<(), Box<dyn std::error::Error>> {
    let mut tape = Tape(Vec::new());
    value.serialize(&mut tape)?;
    let mut file = std::fs::File::create(dir.join(format!("{name}.tape")))?;
    file.write_all(&tape.0)?;
    println!("{name} {}", tape.0.len());
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::path::PathBuf::from(std::env::args().nth(1).ok_or("usage: rsb_dump DIR")?);
    write(&dir, "log", &log::Logs { logs: generate_vec::<_, log::Log>(&mut rng(), 10_000..10_001) })?;
    write(&dir, "mesh", &mesh::Mesh { triangles: generate_vec::<_, mesh::Triangle>(&mut rng(), 125_000..125_001) })?;
    write(
        &dir,
        "minecraft_savedata",
        &minecraft_savedata::Players { players: generate_vec::<_, minecraft_savedata::Player>(&mut rng(), 500..501) },
    )?;
    write(&dir, "mk48", &mk48::Updates { updates: generate_vec(&mut rng(), 1000..1001) })?;
    Ok(())
}
