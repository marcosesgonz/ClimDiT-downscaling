from torch.utils.data import Dataset, TensorDataset
import xarray as xr
import os
import numpy as np
import torch
import pandas as pd

user_path = os.path.dirname(__file__)

# --- Period Configuration ---
# Supports specific 'train', 'val', and 'test' keys.
# If 'train'/'val' are not specified, it uses 'train_val' with random splitting.
PERIODS = {
    'iberia': {
        'train_val': ('01-01-1980', '12-31-2010'),  # Fallback for random split
        # 'train': ('01-01-1980', '12-31-2005'),    # Temporal split start/end
        # 'val':   ('01-01-2006', '12-31-2010'),    # Temporal split start/end
        'test':      ('01-01-2011', '12-31-2020')
    },
    'canarias': {
        'train_val': ('01-01-1990', '12-31-2012'),
        'train': ('01-01-1990', '12-31-2010'),
        'val':   ('01-01-2011', '12-31-2012'),
        'test':      ('01-01-2013', '12-31-2022')
    }
}


class BaseClimateDataset(Dataset):
    """
    Base class with loading, temporal/random split logic,
    and transformation methods (MinMax normalization and Standardization).
    """
    def __init__(self, data_split, split_file_path):
        self.data_split = data_split
        self.split_file_path = split_file_path
        self.data = None

        # Transformation parameters
        self.min_val = None
        self.max_val = None
        self.mean_val = None
        self.std_val = None

    def split_randomly(self, train_val_data, train_val_times):
        """Random 90/10 train-validation split logic."""
        if os.path.exists(self.split_file_path):
            train_mask = np.load(self.split_file_path, allow_pickle=True)
        else:
            nsamples = train_val_data.shape[0]
            train_indices = np.random.choice(np.arange(nsamples), size=int(nsamples * 0.9), replace=False)
            train_mask = np.zeros(nsamples, dtype=bool)
            train_mask[train_indices] = True

            os.makedirs(os.path.dirname(self.split_file_path), exist_ok=True)
            print(f'Saving train_val mask split in {self.split_file_path}.')
            np.save(self.split_file_path, train_mask)

        if self.data_split == 'train':
            return train_val_data[train_mask], train_val_times[train_mask]
        elif self.data_split == 'val':
            return train_val_data[~train_mask], train_val_times[~train_mask]

        return train_val_data, train_val_times

    def _get_time_slice_data(self, ncdata, periods):
        """
        Extracts temporal slice. Prioritizes explicit train/val dates if available.
        Otherwise, uses 'train_val' and applies random split.
        """
        time_dim = 'time' if 'time' in ncdata.coords else 'valid_time'

        def extract(ds_slice):
            return ds_slice.values, np.asarray(ds_slice[time_dim].values, dtype='datetime64[D]')

        # 1. Test split
        if self.data_split == 'test':
            return extract(ncdata.sel({time_dim: slice(*periods['test'])}))

        # 2. Train/Val with explicit temporal dates
        if self.data_split in ['train', 'val'] and self.data_split in periods:
            return extract(ncdata.sel({time_dim: slice(*periods[self.data_split])}))

        # 3. Train/Val/Train_Val using random mask
        if self.data_split in ['train', 'val', 'train_val']:
            sliced_ds = ncdata.sel({time_dim: slice(*periods['train_val'])})
            selected_data, selected_times = extract(sliced_ds)
            if self.data_split == 'train_val':
                return selected_data, selected_times

            return self.split_randomly(selected_data, selected_times)

        if self.data_split == 'all':
            return extract(ncdata)

        raise ValueError(f"Unknown data_split: {self.data_split}")

    def get_date(self, idx, as_string=True):
        """
        Returns the date corresponding to the given index.
        Args:
            idx (int): Tensor index.
            as_string (bool): If True, returns string (YYYY-MM-DD); if False, numpy.datetime64.
        """
        if self.timestamps is None:
            raise ValueError("Timestamps not loaded.")

        ts = self.timestamps[idx]
        if as_string:
            return str(pd.to_datetime(ts).date())
        return ts

    # --- Transformation Methods ---

    def normalize(self, min_val=None, max_val=None):
        """MinMax normalization to [-1, 1] range."""
        if min_val is None and max_val is None:
            min_val = np.nanmin(self.data, axis=(0, 2, 3), keepdims=True)
            max_val = np.nanmax(self.data, axis=(0, 2, 3), keepdims=True)

        self.data = 2 * (self.data - min_val) / (max_val - min_val) - 1
        self.min_val = min_val
        self.max_val = max_val
        return self

    def unnormalize(self, data):
        """Revert MinMax normalization."""
        return 0.5 * (data + 1) * (self.max_val - self.min_val) + self.min_val

    def standarize(self, mean_val=None, std_val=None, pixel_wise=False):
        """Z-score standardization (Mean 0, Std 1)."""
        if mean_val is None and std_val is None:
            calc_axis = 0 if pixel_wise else (0, 2, 3)
            mean_val = np.mean(self.data, axis=calc_axis, keepdims=True)
            std_val = np.std(self.data, axis=calc_axis, keepdims=True)

        self.data = (self.data - mean_val) / std_val
        self.mean_val = mean_val
        self.std_val = std_val
        return self

    def unstandarize(self, data):
        """Revert Z-score standardization."""
        return (data * self.std_val) + self.mean_val

    def compute_monthly_climatology(self):
        """
        Computes monthly pixel-wise climatological mean for each variable.
        Saved to self.monthly_climo with shape (12, C, H, W).
        """
        if self.timestamps is None:
            raise ValueError("Timestamps not loaded.")

        print("Computing monthly climatology baseline...")
        dates = pd.DatetimeIndex(self.timestamps)
        months = dates.month

        _, C, H, W = self.data.shape
        self.monthly_climo = np.zeros((12, C, H, W))

        for m in range(1, 13):
            month_mask = (months == m)
            if np.any(month_mask):
                self.monthly_climo[m - 1] = np.nanmean(self.data[month_mask], axis=0)
            else:
                print('Warning: No data for month', m)
                self.monthly_climo[m - 1] = np.nan

    def get_anomalies(self, indices):
        """
        Returns anomalies for given indices by subtracting monthly climatology.
        Args:
            indices (list or np.array): Day indices to extract.
        Returns:
            np.array: Anomalies array of shape (len(indices), C, H, W).
        """
        if not hasattr(self, 'monthly_climo') or self.monthly_climo is None:
            self.compute_monthly_climatology()

        dates = pd.DatetimeIndex(self.timestamps[indices])
        months = dates.month

        anomalies = np.zeros((len(indices), *self.data.shape[1:]))

        for i, (idx, month) in enumerate(zip(indices, months)):
            anomalies[i] = self.data[idx] - self.monthly_climo[month - 1]

        return anomalies

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return torch.from_numpy(self.data[idx]).float()


class BaseROCIO(BaseClimateDataset):
    """Specific dataset logic for ROCIO observations (log precipitation, imputation, normalization)."""
    def __init__(self, data_split, periods, split_path, variables=None, prec_log_transform=True, nanimputation=True):
        super().__init__(data_split, split_path)
        self.periods = periods
        self.prec_log_transform = prec_log_transform
        assert isinstance(variables, (list, type(None))), "variables must be a list or None"
        self.variables = variables if variables is not None else ['maxtemp', 'mintemp', 'precipitation']
        self.data = self.load_data()
        self.iberian_mask = self.create_mask()

        if nanimputation:
            self.nanimputation()

        if self.prec_log_transform:
            self.apply_log_precipitation()

    @staticmethod
    def get_file_path(var):
        raise NotImplementedError

    @staticmethod
    def crop_data(data):
        raise NotImplementedError

    def load_data(self):
        data_list = []
        captured_times = None
        for var in self.variables:
            file = self.get_file_path(var)
            ncdata = xr.open_dataset(file)[var]
            selected_data, selected_times = self._get_time_slice_data(ncdata, self.periods)
            data_list.append(self.crop_data(selected_data))

            if captured_times is None:
                captured_times = selected_times

        self.timestamps = captured_times
        return np.concatenate(data_list, axis=1)

    def apply_log_precipitation(self):
        if 'precipitation' in self.variables:
            idx = self.variables.index('precipitation')
            self.data[:, idx] = np.log1p(self.data[:, idx])

    def apply_mixed_scaling(self, temp_means=None, temp_stds=None, prec_std=None):
        """
        Applies standardization (Z-score) to temperature channels and
        asymmetric scaling anchored at -1 for precipitation.
        """
        # 1. Temperature standardization
        temp_indices = [i for i, var in enumerate(self.variables) if var != 'precipitation']

        if len(temp_indices) > 0:
            temp_data = self.data[:, temp_indices, :, :]
            if temp_means is None or temp_stds is None:
                temp_means = np.nanmean(temp_data, axis=(0, 2, 3), keepdims=True)
                temp_stds = np.nanstd(temp_data, axis=(0, 2, 3), keepdims=True)

            self.data[:, temp_indices, :, :] = (temp_data - temp_means) / (2 * temp_stds)
            self.temp_means = temp_means
            self.temp_stds = temp_stds

        # 2. Asymmetric scaling anchored at -1 for precipitation: (X / sigma) - 1
        if 'precipitation' in self.variables:
            prec_idx = self.variables.index('precipitation')
            prec_data = self.data[:, prec_idx, :, :]

            if prec_std is None:
                prec_std = np.nanstd(prec_data)

            self.data[:, prec_idx, :, :] = (prec_data / (2 * prec_std)) - 1.0
            self.prec_std = prec_std

        return self

    def unapply_mixed_scaling(self, data):
        """Revert mixed scaling for temperature and precipitation channels."""
        # 1. Revert temperature standardization
        temp_indices = []
        prec_idx = None
        for i, var in enumerate(self.variables):
            if var != 'precipitation':
                temp_indices.append(i)
            else:
                prec_idx = i

        if len(temp_indices) > 0:
            temp_data = data[:, temp_indices, :, :]
            data[:, temp_indices, :, :] = (temp_data * (2 * self.temp_stds)) + self.temp_means

        # 2. Revert precipitation scaling
        if prec_idx is not None:
            prec_data = data[:, prec_idx, :, :]
            prec_data = np.clip(prec_data, a_min=-1.0, a_max=None)  # Avoid negative rain values
            data[:, prec_idx, :, :] = (prec_data + 1.0) * 2 * self.prec_std

        return data

    def untransform_precipitation(self, data):
        if 'precipitation' in self.variables:
            idx = self.variables.index('precipitation')
            data[:, idx] = np.expm1(data[:, idx])
        return data

    def create_mask(self):
        mask = ~np.isnan(self.data[0])
        return mask[0]

    def recover_raw(self, batch_data):
        """Recovers raw un-normalized values based on the scaling method applied."""
        batch_data = batch_data.copy()
        # 1. Revert scaling
        if hasattr(self, 'prec_std') and self.prec_std is not None:
            batch_data = self.unapply_mixed_scaling(batch_data)
        elif self.min_val is not None:
            batch_data = self.unnormalize(batch_data)
        elif self.mean_val is not None:
            batch_data = self.unstandarize(batch_data)

        # 2. Revert log precipitation
        if self.prec_log_transform:
            batch_data = self.untransform_precipitation(batch_data)
        return batch_data

    def nanimputation(self):
        mean_values = np.mean(self.data[:, :, self.iberian_mask], axis=2)
        self.data[:, :, ~self.iberian_mask] = mean_values[..., None]

    @classmethod
    def get_spatial_mask(cls, variable_name_used='maxtemp'):
        """Extract spatial validity mask from a sample file."""
        file_path = cls.get_file_path(variable_name_used)

        with xr.open_dataset(file_path) as ds:
            data = ds[variable_name_used].isel(time=0).values
            cropped = cls.crop_data(data[None, ...])
            mask = ~np.isnan(cropped[0, 0])
        return mask


class BaseERA(BaseClimateDataset):
    """Specific dataset logic for ERA5 atmospheric predictors."""
    def __init__(self, data_split, periods, split_path, variables=None):
        super().__init__(data_split, split_path)
        self.variables = variables if variables is not None else ['msl', 'q', 't', 'u', 'v']
        self.periods = periods
        self.data = self.load_data()

    def get_file_path(self, var):
        raise NotImplementedError

    def crop_data(self, data):
        return data[:, :, ::-1, :]

    def load_data(self):
        data_list = []
        captured_times = None
        for var in self.variables:
            file = self.get_file_path(var)
            ncdata = xr.open_dataset(file)[var]
            selected_data, selected_times = self._get_time_slice_data(ncdata, self.periods)
            if var == 'msl':
                selected_data = np.expand_dims(selected_data, axis=1)
            data_list.append(self.crop_data(selected_data))

            if captured_times is None:
                captured_times = selected_times

        self.timestamps = captured_times
        return np.concatenate(data_list, axis=1)


# --- Concrete Domain Implementations ---

class ROCIOdataset(BaseROCIO):
    def __init__(self, data_split='all', **kwargs):
        split_path = os.path.join(user_path, 'data', 'ROCIO', 'train_val_splt.npy')
        super().__init__(data_split, PERIODS['iberia'], split_path, **kwargs)

    @staticmethod
    def get_file_path(var):
        return os.path.join(user_path, 'data', 'ROCIO', f'ROCIO_IBERIA_{var}_1980_2020.nc')

    @staticmethod
    def crop_data(data):
        return data[:, :, -2:2:-1, 4:]


class ROCIOdatasetCanarias(BaseROCIO):
    def __init__(self, data_split='all', **kwargs):
        split_path = os.path.join(user_path, 'data_canarias', 'ROCIO', 'train_val_splt.npy')
        super().__init__(data_split, PERIODS['canarias'], split_path, **kwargs)

    @staticmethod
    def get_file_path(var):
        return os.path.join(user_path, 'data_canarias', 'ROCIO', f'aemet_rocioplus_{var}_1990_2022_canarybox.nc')

    @staticmethod
    def crop_data(data):
        return data[:, :, ::-1, 2:-1]


class ERAdataset(BaseERA):
    def __init__(self, data_split='all', **kwargs):
        split_path = os.path.join(user_path, 'data', 'ROCIO', 'train_val_splt.npy')
        super().__init__(data_split, PERIODS['iberia'], split_path, **kwargs)

    def get_file_path(self, var):
        return os.path.join(user_path, 'data', 'ERA5', f'ERA_{var}_1980_2020_europa.nc')


class ERAdatasetCanarias(BaseERA):
    def __init__(self, data_split='all', **kwargs):
        split_path = os.path.join(user_path, 'data_canarias', 'ROCIO', 'train_val_splt.npy')
        super().__init__(data_split, PERIODS['canarias'], split_path, **kwargs)

    def get_file_path(self, var):
        return os.path.join(user_path, 'data_canarias', 'ERA5', f'ERA_{var}_1990_2022_canarias.nc')


def prepare_combined_dataset(era_dataset, rocio_dataset, masked_rocio=False):
    assert len(era_dataset) == len(rocio_dataset), "Datasets must have the same number of samples!"
    rocio_data = rocio_dataset.data
    era_data = era_dataset.data

    if masked_rocio:
        rocio_data = rocio_data[:, :, rocio_dataset.iberian_mask]

    def to_tensor(d):
        return torch.from_numpy(d).float() if not isinstance(d, torch.Tensor) else d.float()
    return TensorDataset(to_tensor(era_data), to_tensor(rocio_data))