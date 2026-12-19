"""Point-in-time calendar features with notified amendments."""
import json
from functools import lru_cache
from pathlib import Path

import pandas as pd
import torch

from baselines.deep.data import DeepData
from baselines.features import BaselineData, target_index
from round4.fit import make_tide

CALENDAR_FILE = Path(__file__).with_name('calendar.json')
COLUMNS = ['is_holiday', 'is_makeup_workday', 'holiday_day_fraction']


class HolidayCalendar:
    def __init__(self):
        content = json.loads(CALENDAR_FILE.read_text(encoding='utf8'))
        self.announcements = sorted(content['announcements'],key=lambda item:item['published'])
        self.availability = [pd.Timestamp(n['published'])+pd.Timedelta(days=1) for n in self.announcements]

    @lru_cache(maxsize=12)
    def day_table(self, available_count):
        table = pd.DataFrame(0.,index=pd.date_range('2017-12-30','2021-10-31',freq='D'),columns=COLUMNS)
        for item in self.announcements[:available_count]:
            for first,last in item['blocks']:
                days = pd.date_range(first,last,freq='D')
                table.loc[days,COLUMNS] = [(1.,0.,index/8) for index in range(1,len(days)+1)]
            for d in item['makeup']:
                table.loc[d,COLUMNS] = (0.,1.,0.)
        return table

    def features(self, index, origin):
        count = sum(d <= pd.Timestamp(origin) for d in self.availability)
        days = index.normalize()
        table = self.day_table(count)
        if not days.isin(table.index).all():
            raise ValueError('Dates are outside the audited calendar range')
        return table.loc[days].set_axis(index)


class HolidayTreeData(BaselineData):
    def __init__(self, frame, training, calendar):
        super().__init__(frame,training)
        self.calendar = calendar

    def features(self, origin):
        original = super().features(origin)
        return original.join(self.calendar.features(original.index, origin))


class HolidayDeepData(DeepData):
    def __init__(self, frame, training, calendar):
        super().__init__(frame,training)
        self.calendar = calendar

    def inputs(self, origin, transform):
        import numpy as np
        history, past, future, events = super().inputs(origin,transform)
        idx = target_index(origin)
        dates = self.frame.index[self.position(origin)-self.context:self.position(origin)].append(idx)
        extra = self.calendar.features(dates, origin).to_numpy(dtype='float32')
        return (history,np.column_stack((past,extra[:self.context])),
                np.column_stack((future,extra[self.context:])),events)


class HolidayProjection(torch.nn.Module):
    def __init__(self, original):
        super().__init__()
        self.original = original
        self.calendar = torch.nn.Linear(len(COLUMNS), 2, bias=False)
        torch.nn.init.zeros_(self.calendar.weight)

    def forward(self, values):
        return self.original(values[..., :-len(COLUMNS)]) + self.calendar(values[..., -len(COLUMNS):])


def holiday_tide(architecture, variant):
    model = make_tide(architecture,variant)
    model.backbone.projection = HolidayProjection(model.backbone.projection)
    return model
