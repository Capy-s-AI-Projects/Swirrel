use swirrel::cli::{self, Outcome};

fn main() -> std::process::ExitCode {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("error")).init();
    match cli::run(std::env::args().skip(1)) {
        Ok(Outcome::Done) => std::process::ExitCode::SUCCESS,
        Ok(Outcome::OpenApp(file)) => match swirrel::app::run(file) {
            Ok(()) => std::process::ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("swirrel: {e:#}");
                std::process::ExitCode::FAILURE
            }
        },
        Err(e) => {
            eprintln!("swirrel: {e:#}");
            std::process::ExitCode::FAILURE
        }
    }
}
