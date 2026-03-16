# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""ParkerJones2025 (LibriBrain) MEG dataset implementation.

MEG dataset of subjects listening to Sherlock Holmes audiobooks.
Data is provided as pre-processed H5 files with separate events TSV files.
"""

import json
import typing as tp
from pathlib import Path

import h5py
import mne
import numpy as np
import pandas as pd

from ..data import BaseData
from .utils import add_sentences


# List of tasks (Sherlock episodes)
TASKS = [f"Sherlock{i}" for i in range(1, 8)]  # Sherlock1 through Sherlock7


class ParkerJones2025(BaseData):
    """LibriBrain MEG dataset - subjects listening to Sherlock audiobooks.

    The dataset contains pre-processed MEG recordings stored in H5 files,
    with corresponding events in TSV format.
    """

    # Timeline level attributes
    session: str
    task: str
    run: str

    # Study level class variables
    DEFAULT_PATH: tp.ClassVar[Path] = Path("/data/engs-pnpl/datasets/LibriBrain")
    url: tp.ClassVar[str] = ""  # TODO: Add publication URL when available
    bibtex: tp.ClassVar[str] = ""
    licence: tp.ClassVar[str] = ""
    device: tp.ClassVar[str] = "Meg"
    description: tp.ClassVar[str] = """
    MEG dataset of subjects listening to Sherlock Holmes audiobooks (LibriBrain).
    """
    requirements: tp.ClassVar[tp.Tuple[str, ...]] = ("h5py>=3.0.0",)

    @classmethod
    def _download(cls, path: Path) -> None:
        """Dataset download is not yet publicly available."""
        raise NotImplementedError("Dataset not available to download yet.")

    @classmethod
    def _iter_timelines(cls, path: str | Path) -> tp.Iterator["ParkerJones2025"]:
        """Iterate over all valid timelines in the dataset."""
        # Always use the hardcoded default path
        path = cls.DEFAULT_PATH
        assert path.exists(), f"Data path does not exist: {path}"

        serialized_dir = path / "serialized"

        for task in TASKS:
            task_dir = serialized_dir / task / "derivatives"
            if not task_dir.exists():
                continue

            serialised_dir = task_dir / "serialised"
            events_dir = task_dir / "events"

            if not serialised_dir.exists() or not events_dir.exists():
                continue

            # Find all H5 files and extract subject/session/run combinations
            for h5_file in sorted(serialised_dir.glob("sub-*_ses-*_task-*_run-*_proc-*.h5")):
                # Parse filename: sub-{N}_ses-{N}_task-{task}_run-{N}_proc-*.h5
                parts = h5_file.stem.split("_")
                subject = parts[0].replace("sub-", "")
                session = parts[1].replace("ses-", "")
                run = parts[3].replace("run-", "")

                # Check corresponding events file exists
                events_pattern = f"sub-{subject}_ses-{session}_task-{task}_run-{run}_events.tsv"
                events_file = events_dir / events_pattern

                if events_file.exists():
                    yield cls(
                        path=path,
                        subject=subject,
                        session=session,
                        task=task,
                        run=run,
                    )

    def _get_h5_file_path(self) -> Path:
        """Get the path to the H5 file for this timeline."""
        serialised_dir = (
            Path(self.path) / "serialized" / self.task / "derivatives" / "serialised"
        )
        pattern = f"sub-{self.subject}_ses-{self.session}_task-{self.task}_run-{self.run}_proc-*.h5"
        h5_files = list(serialised_dir.glob(pattern))
        if not h5_files:
            raise FileNotFoundError(f"No H5 file found matching pattern: {pattern}")
        return h5_files[0]  # Take first match if multiple processing versions

    def _get_events_file_path(self) -> Path:
        """Get the path to the events TSV file for this timeline."""
        events_dir = Path(self.path) / "serialized" / self.task / "derivatives" / "events"
        events_file = (
            events_dir
            / f"sub-{self.subject}_ses-{self.session}_task-{self.task}_run-{self.run}_events.tsv"
        )
        return events_file

    def _load_sensor_positions(self) -> list:
        """Load sensor positions from JSON file.

        Returns a list of [x, y, z] positions indexed by channel number.
        """
        sensor_file = Path(self.path) / "libribrain_sensor_xyz.json"
        with open(sensor_file, "r") as f:
            return json.load(f)

    def _load_raw(self, timeline: str) -> mne.io.RawArray:
        """Load MEG data from H5 file and create MNE RawArray with sensor positions.

        The timeline parameter ensures unique cache naming but is not used directly.
        """
        h5_file = self._get_h5_file_path()

        with h5py.File(h5_file, "r") as f:
            # Read data attributes
            ch_names_raw = f.attrs["channel_names"]
            ch_types_raw = f.attrs["channel_types"]
            sample_frequency = float(f.attrs["sample_frequency"])

            # Parse channel names (comma-and-space separated)
            ch_names = [name.strip() for name in ch_names_raw.split(",")]
            ch_types_list = [ct.strip() for ct in ch_types_raw.split(",")]

            # Read MEG data: shape (306, N)
            data = f["data"][:]  # float32 array

        # Map channel types to MNE-compatible types
        ch_types = self._map_channel_types(ch_types_list)

        # Create MNE Info object
        info = mne.create_info(
            ch_names=ch_names,
            sfreq=sample_frequency,
            ch_types=ch_types,
            verbose=False,
        )

        # Create RawArray
        raw = mne.io.RawArray(data, info, verbose=False)

        # Load and apply sensor positions
        sensor_positions = self._load_sensor_positions()
        montage = self._create_montage(ch_names, sensor_positions)
        if montage is not None:
            raw.set_montage(montage, on_missing="ignore")

        return raw

    def _map_channel_types(self, channel_types: list) -> list:
        """Map channel types to MNE-compatible types."""
        type_mapping = {
            "mag": "mag",
            "grad": "grad",
            "magnetometer": "mag",
            "gradiometer": "grad",
            "meg": "meg",
        }
        return [type_mapping.get(ct.lower(), "misc") for ct in channel_types]

    def _create_montage(
        self,
        channel_names: list,
        sensor_positions: list,
    ) -> mne.channels.DigMontage | None:
        """Create MNE DigMontage from sensor position data.

        sensor_positions: list of [x, y, z] arrays indexed by channel number
        """
        if len(sensor_positions) != len(channel_names):
            return None

        # Build channel position dictionary
        ch_pos = {}
        for i, ch_name in enumerate(channel_names):
            pos = sensor_positions[i]
            # Positions should be in meters for MNE
            ch_pos[ch_name] = np.array(pos)

        if not ch_pos:
            return None

        # Create DigMontage
        montage = mne.channels.make_dig_montage(ch_pos=ch_pos, coord_frame="head")
        return montage

    def _process_events(self, events_df: pd.DataFrame) -> pd.DataFrame:
        """Process events dataframe to match neuralset format.

        Input columns: idx, wavile, kind, segment, sentenceidx, wordidx, phonemeidx,
                       timemeg, timeds, timechapter, timesentence, duration
        """
        processed = []

        for _, row in events_df.iterrows():
            kind = row["kind"]

            # Skip silence events and events with negative duration
            if kind == "silence":
                continue
            if row["duration"] < 0:
                continue

            event = {
                "start": row["timemeg"],
                "duration": row["duration"],
                "sequence_id": row["sentenceidx"],
                "condition": "sentence",
                "language": "english",
            }

            if kind == "word":
                event["type"] = "Word"
                event["text"] = str(row.get("segment", ""))
            elif kind == "phoneme":
                event["type"] = "Phoneme"
                event["text"] = str(row.get("segment", ""))
                # Add small offset to phoneme times to prevent overlap with word events
                event["start"] += 1e-6
            else:
                # Skip other event types
                continue

            processed.append(event)

        result_df = pd.DataFrame(processed)

        # Sort by start time
        result_df = result_df.sort_values("start").reset_index(drop=True)

        return result_df

    def _load_events(self) -> pd.DataFrame:
        """Load and parse events from TSV file."""
        events_file = self._get_events_file_path()

        # Read events TSV
        events_df = pd.read_csv(events_file, sep="\t")

        # Process events to neuralset format
        events = self._process_events(events_df)

        # Add sentence-level information
        events = add_sentences(events, column_to_group="sequence_id")

        # Add MEG event using lazy loading URI pattern
        uri = f"method:_load_raw?timeline={self.timeline}"

        # Get MEG metadata by loading raw briefly
        raw = self._load_raw(self.timeline)
        freq = float(raw.info["sfreq"])
        start = 0.0  # H5 data starts at time 0
        duration = raw.times[-1] - raw.times[0]

        meg_event = {
            "type": "Meg",
            "filepath": uri,
            "start": start,
            "frequency": freq,
            "duration": duration,
        }

        events = pd.concat([pd.DataFrame([meg_event]), events], ignore_index=True)

        return events
