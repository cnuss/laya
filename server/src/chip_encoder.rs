//! The compiled encoder on the Hailo chip.
use std::ffi::{CStr, CString, c_char, c_int};

#[repr(C)]
struct ChipEncoderHandle {
    _private: [u8; 0],
}

unsafe extern "C" {
    fn chip_encoder_open(hef: *const u8, hef_size: usize, status: *mut c_int) -> *mut ChipEncoderHandle;
    fn chip_encoder_close(encoder: *mut ChipEncoderHandle);
    fn chip_encoder_input(encoder: *mut ChipEncoderHandle, name: *const c_char, length: *mut usize) -> *mut f32;
    fn chip_encoder_output(encoder: *mut ChipEncoderHandle, name: *const c_char, length: *mut usize) -> *const f32;
    fn chip_encoder_run(encoder: *mut ChipEncoderHandle) -> c_int;
    fn hailo_status_text(status: c_int) -> *const c_char;
}

pub struct ChipEncoder(*mut ChipEncoderHandle);

fn hailo_error(action: &str, status: c_int) -> String {
    let text = unsafe { CStr::from_ptr(hailo_status_text(status)) };
    format!("{action}: {} ({status})", text.to_string_lossy())
}

impl ChipEncoder {
    pub fn open(hef: &[u8]) -> Result<Self, String> {
        let mut status = 0;
        let handle = unsafe { chip_encoder_open(hef.as_ptr(), hef.len(), &mut status) };
        if handle.is_null() { Err(hailo_error("loading the model onto the chip", status)) } else { Ok(Self(handle)) }
    }

    pub fn input(&mut self, name: &str) -> Result<&mut [f32], String> {
        let c_name = CString::new(name).map_err(|error| error.to_string())?;
        let mut length = 0;
        let values = unsafe { chip_encoder_input(self.0, c_name.as_ptr(), &mut length) };
        if values.is_null() {
            return Err(format!("the compiled model has no input {name}"));
        }
        Ok(unsafe { std::slice::from_raw_parts_mut(values, length) })
    }

    fn run_once(&mut self, output_name: &str) -> Result<&[f32], String> {
        let c_name = CString::new(output_name).map_err(|error| error.to_string())?;
        let status = unsafe { chip_encoder_run(self.0) };
        if status != 0 {
            return Err(hailo_error("running the encoder", status));
        }
        let mut length = 0;
        let values = unsafe { chip_encoder_output(self.0, c_name.as_ptr(), &mut length) };
        if values.is_null() {
            return Err(format!("the compiled model has no output {output_name}"));
        }
        Ok(unsafe { std::slice::from_raw_parts(values, length) })
    }

    /// The output of this name; an empty name means the model's only output.
    /// Runs the inputs twice: HailoRT can report success for a run whose output is wrong.
    pub fn hidden_states(&mut self, output_name: &str) -> Result<Vec<f32>, String> {
        let first_run = self.run_once(output_name)?.to_vec();
        if self.run_once(output_name)? != first_run.as_slice() {
            return Err("two runs of the same input gave different hidden states".into());
        }
        if first_run.iter().all(|value| *value == 0.0) {
            return Err("the chip returned only zeros".into());
        }
        Ok(first_run)
    }
}

impl Drop for ChipEncoder {
    fn drop(&mut self) {
        unsafe { chip_encoder_close(self.0) }
    }
}
